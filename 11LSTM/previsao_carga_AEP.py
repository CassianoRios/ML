# =========================================================================
# PREVISÃO DE CARGA ELÉTRICA (AEP) - LSTM - HORIZONTE DE 1 HORA
# =========================================================================
# Avaliação walk-forward one-step-ahead: cada hora do teste é prevista
# usando apenas as medições REAIS das horas anteriores (sem realimentar
# previsões), simulando o cenário operacional de prever de hora em hora.
#
# CORREÇÕES aplicadas em relação à versão original:
#   1. squeeze(-1) em vez de squeeze() -> evita quebra com batch de tamanho 1
#   2. StandardScaler em vez de MinMaxScaler -> robusto a picos do teste
#      maiores que o máximo visto no treino
#   3. Codificação cíclica do dia do ano ciente de anos bissextos (365/366)
#   4. Scaler salvo em disco junto com os pesos (modelo reutilizável)
#   5. Baselines de comparação (persistência e sazonal-ingênuo de 24h)
#
# MELHORIAS aplicadas:
#   6. Features de calendário da HORA-ALVO como entrada extra (são
#      conhecidas de antemão -> informação gratuita, sem vazamento)
#   7. Rede menor (2 camadas LSTM x 128) -> menos overfitting, mais rápida
#   8. Gradient clipping -> evita explosão de gradiente na LSTM
#   9. HuberLoss -> alinhada com a métrica final (MAE) e menos sensível
#      a outliers que o MSE
#  10. Caminho do CSV configurável (portabilidade)
#  11. Métrica de erro por hora do dia (onde o modelo erra mais?)

import copy
import random
import os

import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

# =========================================================================
# CONFIGURAÇÕES GERAIS
# =========================================================================
# Caminho relativo por padrão; ajuste conforme a localização do CSV na sua máquina
CAMINHO_CSV = os.getenv('AEP_CSV', 'AEP_hourly.csv')

LOOKBACK = 72        # 72 horas = 3 dias de memória sequencial
EPOCAS = 100
BATCH_SIZE = 128
HIDDEN_SIZE = 128    # (7) reduzido de 256 -> suficiente para 1 passo à frente
NUM_LAYERS = 2       # (7) reduzido de 4
FC_SIZE = 32
DROPOUT = 0.25
PATIENCE_EARLY_STOP = 10

# =========================================================================
# FIXAÇÃO DE SEMENTE (SEED) PARA REPRODUTIBILIDADE
# =========================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

print("Versão PyTorch:", torch.__version__)

color_pal = sns.color_palette()
plt.style.use('fivethirtyeight')

# =========================================================================
# CARREGAMENTO E ORDENAÇÃO CRONOLÓGICA DA BASE
# =========================================================================
base = pd.read_csv(CAMINHO_CSV)
base = base.set_index('Datetime')
base.index = pd.to_datetime(base.index)
base = base.sort_index()
# Remove duplicatas de índice (horário de verão pode gerar horas repetidas)
base = base[~base.index.duplicated(keep='first')]

assert base.index.is_monotonic_increasing, "Série temporal fora de ordem!"

base.plot(style='.',
          figsize=(15, 5),
          color=color_pal[0],
          title='AEP Energy Use in MW')
plt.show()

# =========================================================================
# FEATURE ENGINEERING - VARIÁVEIS CÍCLICAS DE CALENDÁRIO
# =========================================================================
def criar_caracteristicas(base):
    base = base.copy()
    hora = base.index.hour
    diadasemana = base.index.dayofweek
    mes = base.index.month
    diadoano = base.index.dayofyear

    # (3) Anos bissextos têm 366 dias; dividir sempre por 365 faria o dia 366
    # "colidir" com o dia 1. Usamos o número real de dias de cada ano.
    dias_no_ano = np.where(base.index.is_leap_year, 366, 365)

    base['hora_sin'] = np.sin(2 * np.pi * hora / 24.0)
    base['hora_cos'] = np.cos(2 * np.pi * hora / 24.0)
    base['mes_sin'] = np.sin(2 * np.pi * mes / 12.0)
    base['mes_cos'] = np.cos(2 * np.pi * mes / 12.0)
    base['diadasemana_sin'] = np.sin(2 * np.pi * diadasemana / 7.0)
    base['diadasemana_cos'] = np.cos(2 * np.pi * diadasemana / 7.0)
    base['diadoano_sin'] = np.sin(2 * np.pi * diadoano / dias_no_ano)
    base['diadoano_cos'] = np.cos(2 * np.pi * diadoano / dias_no_ano)
    return base

base = criar_caracteristicas(base)
base = base.dropna()

# =========================================================================
# DIVISÃO TREINO/TESTE (HOLDOUT CRONOLÓGICO 80/20)
# =========================================================================
split = int(len(base) * 0.8)
base_treinamento = base[:split]
base_teste = base[split:]

# A coluna 0 (AEP_MW) é o alvo; as demais são as features cíclicas de calendário
features = [
    'AEP_MW',
    'hora_sin',
    'hora_cos',
    'diadasemana_sin',
    'diadasemana_cos',
    'mes_sin',
    'mes_cos',
    'diadoano_sin',
    'diadoano_cos'
]

base_treinamento_features = base_treinamento[features].values

# (2) StandardScaler (média 0, desvio 1): diferente do MinMaxScaler, não
# "estoura" quando o teste tem picos acima do máximo do treino.
# O FIT continua acontecendo APENAS no treino para evitar Data Leakage.
normalizador = StandardScaler()
base_treinamento_normalizada = normalizador.fit_transform(base_treinamento_features)

# =========================================================================
# CONSTRUÇÃO DAS JANELAS DESLIZANTES
# =========================================================================
# (6) Além da janela do passado (X_seq), extraímos as features de calendário
# da hora-alvo (X_cal). Elas são conhecidas de antemão (sabemos que hora será
# a próxima hora!), então não há vazamento — é informação gratuita que ajuda
# o modelo nas viradas de padrão (ex.: madrugada -> manhã).
def criar_janelas(dados, lookback):
    X_seq, X_cal, y = [], [], []
    for i in range(lookback, len(dados)):
        X_seq.append(dados[i - lookback:i, :])   # passado real (todas as colunas)
        X_cal.append(dados[i, 1:])               # calendário da hora-alvo (sem AEP_MW!)
        y.append(dados[i, 0])                    # alvo = carga real da hora i
    return np.array(X_seq), np.array(X_cal), np.array(y)

X_seq, X_cal, y = criar_janelas(base_treinamento_normalizada, LOOKBACK)

X_seq = torch.tensor(X_seq, dtype=torch.float32)
X_cal = torch.tensor(X_cal, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

dataset = torch.utils.data.TensorDataset(X_seq, X_cal, y)

# DIVISÃO DE VALIDAÇÃO CRONOLÓGICA: 90% treino / 10% validação (early stopping)
train_size = int(0.9 * len(dataset))

train_dataset = torch.utils.data.Subset(dataset, range(0, train_size))
val_dataset = torch.utils.data.Subset(dataset, range(train_size, len(dataset)))

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================================================================
# ARQUITETURA DA REDE (LSTM + CABEÇA LINEAR COM FEATURES DE CALENDÁRIO)
# =========================================================================
class RegressorLSTM(nn.Module):
    def __init__(self, input_dim, cal_dim):
        super().__init__()

        self.lstm = nn.LSTM(input_size=input_dim,
                            hidden_size=HIDDEN_SIZE,
                            num_layers=NUM_LAYERS,
                            dropout=DROPOUT,
                            batch_first=True)

        self.dropout = nn.Dropout(DROPOUT)

        # (6) A camada linear recebe o resumo da LSTM CONCATENADO com o
        # calendário da hora que queremos prever
        self.fc1 = nn.Linear(HIDDEN_SIZE + cal_dim, FC_SIZE)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(FC_SIZE, 1)

    def forward(self, x_seq, x_cal):
        out, _ = self.lstm(x_seq)
        out = out[:, -1, :]  # inteligência do último timestep

        out = torch.cat([out, x_cal], dim=1)  # (6) anexa o calendário do alvo

        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

num_features = X_seq.shape[2]
num_cal = X_cal.shape[1]
regressor = RegressorLSTM(input_dim=num_features, cal_dim=num_cal)

# (9) HuberLoss: comporta-se como MSE perto de zero e como MAE longe de zero.
# Fica alinhada com a métrica final (MAE) e sofre menos com outliers.
criterion = nn.HuberLoss()

optimizer = torch.optim.Adam(regressor.parameters(), lr=0.001)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

regressor.to(device)

# =========================================================================
# LOOP DE TREINAMENTO COM EARLY STOPPING
# =========================================================================
best_val_loss = float('inf')
epochs_no_improve = 0
best_model_weights = None

history_train_loss = []
history_val_loss = []

for epoch in range(EPOCAS):
    regressor.train()
    running_loss = 0.

    for inputs_seq, inputs_cal, labels in train_loader:
        inputs_seq = inputs_seq.to(device)
        inputs_cal = inputs_cal.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = regressor(inputs_seq, inputs_cal)
        # (1) squeeze(-1) remove APENAS a dimensão de saída [batch, 1] -> [batch].
        # O squeeze() puro zeraria todas as dimensões unitárias e quebraria
        # (broadcast silencioso) quando o último batch tivesse 1 amostra.
        outputs = outputs.squeeze(-1)

        loss = criterion(outputs, labels)
        loss.backward()

        # (8) Gradient clipping: evita explosão de gradiente, comum em LSTMs
        torch.nn.utils.clip_grad_norm_(regressor.parameters(), max_norm=1.0)

        optimizer.step()
        running_loss += loss.item()

    running_loss /= len(train_loader)

    regressor.eval()
    val_loss = 0.
    with torch.no_grad():
        for inputs_seq, inputs_cal, labels in val_loader:
            inputs_seq = inputs_seq.to(device)
            inputs_cal = inputs_cal.to(device)
            labels = labels.to(device)

            outputs = regressor(inputs_seq, inputs_cal)
            outputs = outputs.squeeze(-1)  # (1)

            loss = criterion(outputs, labels)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    history_train_loss.append(running_loss)
    history_val_loss.append(val_loss)

    scheduler.step(val_loss)

    print(f'ÉPOCA {epoch+1:3d} FINALIZADA | Custo Treino: {running_loss:03.6f} | Custo Validação: {val_loss:03.6f}')

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        best_model_weights = copy.deepcopy(regressor.state_dict())
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE_EARLY_STOP:
            print(f'\nEarly Stopping acionado na Época {epoch+1}! O modelo parou de conseguir aprender.')
            break

if best_model_weights is not None:
    regressor.load_state_dict(best_model_weights)
    print("\nMelhores pesos restaurados no modelo com sucesso!")

# Curvas de Aprendizado
plt.figure(figsize=(10, 6))
plt.plot(history_train_loss, label='Treino (Train Loss)')
plt.plot(history_val_loss, label='Validação (Validation Loss)')
plt.title('Curvas de Aprendizado (Learning Curves)')
plt.xlabel('Épocas')
plt.ylabel('Custo (HuberLoss)')
plt.legend()
plt.show()

# =========================================================================
# AVALIAÇÃO WALK-FORWARD NA BASE DE TESTE (1 HORA À FRENTE, DADOS REAIS)
# =========================================================================
base_teste_features = base_teste[features].values

# Apenas .transform() (sem fit) — mesmas balizas do treino, sem vazamento
base_teste_normalizada = normalizador.transform(base_teste_features)

# Janela mestra: as últimas LOOKBACK horas do TREINO coladas antes do TESTE,
# para que a primeira hora do teste já tenha contexto imediato
base_total = np.vstack((
    base_treinamento_normalizada[-LOOKBACK:],
    base_teste_normalizada
))

# Janelas usando SOMENTE dados reais (nunca realimenta previsões do modelo)
X_test_seq, X_test_cal, y_test = criar_janelas(base_total, LOOKBACK)

X_test_seq = torch.tensor(X_test_seq, dtype=torch.float32)
X_test_cal = torch.tensor(X_test_cal, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

test_dataset = torch.utils.data.TensorDataset(X_test_seq, X_test_cal, y_test)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False)

regressor.eval()

predictions = []
targets = []

with torch.no_grad():
    for inputs_seq, inputs_cal, labels in test_loader:
        inputs_seq = inputs_seq.to(device)
        inputs_cal = inputs_cal.to(device)

        outputs = regressor(inputs_seq, inputs_cal)

        predictions.append(outputs.squeeze(-1).cpu())  # (1)
        targets.append(labels.cpu())

predictions = torch.cat(predictions).numpy()
targets = torch.cat(targets).numpy()

# =========================================================================
# REVERSÃO DA NORMALIZAÇÃO (DE VOLTA PARA MEGAWATTS)
# =========================================================================
# O StandardScaler opera coluna a coluna: basta reverter a coluna 0 (AEP_MW)
# usando a média e o desvio aprendidos no treino
predictions_inv = predictions * normalizador.scale_[0] + normalizador.mean_[0]
targets_inv = targets * normalizador.scale_[0] + normalizador.mean_[0]

mae = mean_absolute_error(targets_inv, predictions_inv)
mape = np.mean(np.abs((targets_inv - predictions_inv) / targets_inv)) * 100

# =========================================================================
# (5) BASELINES DE COMPARAÇÃO
# =========================================================================
# Para horizonte de 1 hora a persistência é um baseline fortíssimo em carga
# elétrica. Se a LSTM não vencer esses baselines, ela não agrega valor real.
carga_real_teste = base_teste['AEP_MW'].values
carga_real_treino = base_treinamento['AEP_MW'].values

# Persistência: previsão da hora i = valor real da hora i-1
persistencia = np.concatenate(([carga_real_treino[-1]], carga_real_teste[:-1]))

# Sazonal-ingênuo: previsão da hora i = valor real da mesma hora do dia anterior
sazonal_24h = np.concatenate((carga_real_treino[-24:], carga_real_teste[:-24]))

mae_persist = mean_absolute_error(carga_real_teste, persistencia)
mape_persist = np.mean(np.abs((carga_real_teste - persistencia) / carga_real_teste)) * 100

mae_sazonal = mean_absolute_error(carga_real_teste, sazonal_24h)
mape_sazonal = np.mean(np.abs((carga_real_teste - sazonal_24h) / carga_real_teste)) * 100

print("\n===================== RESULTADOS NO TESTE =====================")
print(f"LSTM                  | MAE: {mae:8.2f} MW | MAPE: {mape:5.2f}%")
print(f"Persistência (t-1)    | MAE: {mae_persist:8.2f} MW | MAPE: {mape_persist:5.2f}%")
print(f"Sazonal-ingênuo (t-24)| MAE: {mae_sazonal:8.2f} MW | MAPE: {mape_sazonal:5.2f}%")
print("================================================================")

# Comparação visual Real vs Previsão
plt.figure(figsize=(15, 5))
plt.plot(targets_inv, label='Real')
plt.plot(predictions_inv, label='Previsão')
plt.legend()
plt.title('Previsão de Carga (1 hora à frente)')
plt.show()

# =========================================================================
# (11) ERRO POR HORA DO DIA - ONDE O MODELO ERRA MAIS?
# =========================================================================
# O MAPE global esconde erros concentrados: o modelo pode ir bem na madrugada
# (carga estável) e mal nos picos, que é onde a previsão mais importa.
erros_df = pd.DataFrame({
    'erro_abs': np.abs(targets_inv - predictions_inv),
    'hora': base_teste.index.hour
})
mae_por_hora = erros_df.groupby('hora')['erro_abs'].mean()

plt.figure(figsize=(12, 5))
mae_por_hora.plot(kind='bar', color=color_pal[1])
plt.title('MAE por Hora do Dia (Teste)')
plt.xlabel('Hora do dia')
plt.ylabel('MAE (MW)')
plt.show()

# =========================================================================
# (4) PERSISTÊNCIA DO MODELO COMPLETO (PESOS + SCALER)
# =========================================================================
# Sem o scaler o .pth é inutilizável em produção: as previsões dependem
# exatamente das mesmas balizas de normalização usadas no treino.
torch.save(regressor.state_dict(), "melhor_modelo_LSTM2.pth")
joblib.dump(normalizador, "normalizador_LSTM2.joblib")
print("\nModelo e scaler salvos: melhor_modelo_LSTM2.pth + normalizador_LSTM2.joblib")
