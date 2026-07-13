# =========================================================================
# PREVISÃO CEGA DE 1 MÊS - MODELO DIRETO MULTI-HORIZONTE (MIMO) - AEP
# =========================================================================
# Script autocontido: TREINA um modelo direto multi-horizonte e depois faz
# a PREVISÃO CEGA de 30 dias (720 horas).
#
# Diferença fundamental para a abordagem recursiva (previsao_cega_mes_AEP.py):
#
#   RECURSIVO: o modelo prevê 1 hora e a previsão é realimentada 720 vezes.
#              O erro de cada passo contamina todos os seguintes.
#
#   DIRETO (MIMO - Multiple Input Multiple Output): o modelo é TREINADO para
#              prever um BLOCO de 24 horas de uma só vez. O gradiente ensina
#              a rede a acertar a hora 1 E a hora 24 simultaneamente.
#              Para o mês cego, realimentamos blocos inteiros: apenas 30
#              realimentações em vez de 720 -> muito menos acúmulo de erro.
#
# A única informação "do futuro" usada na previsão é o CALENDÁRIO das horas
# alvo (conhecido de antemão para qualquer data). Os valores reais do mês
# previsto só entram na comparação final.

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
CAMINHO_CSV = os.getenv('AEP_CSV', 'AEP_hourly.csv')

LOOKBACK = 72          # 3 dias de memória sequencial
HORIZONTE = 24         # o modelo prevê 24 horas DE UMA SÓ VEZ (bloco diário)
HORIZONTE_MES = 720    # 30 dias de previsão cega (30 blocos de 24h)
EPOCAS = 100
BATCH_SIZE = 128
HIDDEN_SIZE = 128
NUM_LAYERS = 2
FC_SIZE = 64           # maior que no modelo de 1 saída: alimenta 24 saídas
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
# CARREGAMENTO E PREPARAÇÃO DA BASE
# =========================================================================
base = pd.read_csv(CAMINHO_CSV)
base = base.set_index('Datetime')
base.index = pd.to_datetime(base.index)
base = base.sort_index()
base = base[~base.index.duplicated(keep='first')]

def criar_caracteristicas_calendario(indice):
    """Gera as 8 features cíclicas de calendário para qualquer DatetimeIndex,
    inclusive datas futuras que não existem na base."""
    hora = indice.hour
    diadasemana = indice.dayofweek
    mes = indice.month
    diadoano = indice.dayofyear
    dias_no_ano = np.where(indice.is_leap_year, 366, 365)

    return np.column_stack([
        np.sin(2 * np.pi * hora / 24.0),
        np.cos(2 * np.pi * hora / 24.0),
        np.sin(2 * np.pi * diadasemana / 7.0),
        np.cos(2 * np.pi * diadasemana / 7.0),
        np.sin(2 * np.pi * mes / 12.0),
        np.cos(2 * np.pi * mes / 12.0),
        np.sin(2 * np.pi * diadoano / dias_no_ano),
        np.cos(2 * np.pi * diadoano / dias_no_ano),
    ])

# Matriz na ordem: [AEP_MW, 8 features de calendário]
cal = criar_caracteristicas_calendario(base.index)
matriz = np.column_stack([base['AEP_MW'].values, cal])

# Holdout cronológico 80/20: o "presente" é o fim do treino;
# o mês cego a prever é o início do período de teste
split = int(len(base) * 0.8)
matriz_treino = matriz[:split]
indice_treino = base.index[:split]
indice_teste = base.index[split:]

# Normalização ajustada APENAS no treino (sem Data Leakage)
normalizador = StandardScaler()
matriz_treino_norm = normalizador.fit_transform(matriz_treino)

# =========================================================================
# JANELAS MULTI-HORIZONTE: ALVO = VETOR COM AS PRÓXIMAS 24 HORAS
# =========================================================================
def criar_janelas(dados, lookback, horizonte):
    X_seq, X_cal, y = [], [], []
    # o "- horizonte + 1" garante que sempre existam 24 horas completas de alvo
    for i in range(lookback, len(dados) - horizonte + 1):
        X_seq.append(dados[i - lookback:i, :])
        # calendário das 24 horas-alvo, achatado (24 x 8 = 192 valores)
        X_cal.append(dados[i:i + horizonte, 1:].flatten())
        # alvo = vetor com as 24 cargas futuras (não mais 1 escalar!)
        y.append(dados[i:i + horizonte, 0])
    return np.array(X_seq), np.array(X_cal), np.array(y)

X_seq, X_cal, y = criar_janelas(matriz_treino_norm, LOOKBACK, HORIZONTE)

X_seq = torch.tensor(X_seq, dtype=torch.float32)
X_cal = torch.tensor(X_cal, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

dataset = torch.utils.data.TensorDataset(X_seq, X_cal, y)

# Validação cronológica 90/10 para o early stopping
train_size = int(0.9 * len(dataset))
train_dataset = torch.utils.data.Subset(dataset, range(0, train_size))
val_dataset = torch.utils.data.Subset(dataset, range(train_size, len(dataset)))

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =========================================================================
# ARQUITETURA MIMO: LSTM + CABEÇA LINEAR COM 24 SAÍDAS
# =========================================================================
class RegressorLSTMDireto(nn.Module):
    def __init__(self, input_dim, cal_dim, horizonte):
        super().__init__()

        self.lstm = nn.LSTM(input_size=input_dim,
                            hidden_size=HIDDEN_SIZE,
                            num_layers=NUM_LAYERS,
                            dropout=DROPOUT,
                            batch_first=True)

        self.dropout = nn.Dropout(DROPOUT)

        # Resumo da LSTM + calendário das 24 horas-alvo
        self.fc1 = nn.Linear(HIDDEN_SIZE + cal_dim, FC_SIZE)
        self.relu = nn.ReLU()

        # A saída final tem HORIZONTE nós: as 24 horas previstas de uma vez
        self.fc2 = nn.Linear(FC_SIZE, horizonte)

    def forward(self, x_seq, x_cal):
        out, _ = self.lstm(x_seq)
        out = out[:, -1, :]
        out = torch.cat([out, x_cal], dim=1)
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        return self.fc2(out)   # shape [batch, 24]

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

num_features = X_seq.shape[2]   # 9
num_cal = X_cal.shape[1]        # 192 (24 horas x 8 features)

regressor = RegressorLSTMDireto(input_dim=num_features, cal_dim=num_cal, horizonte=HORIZONTE)

criterion = nn.HuberLoss()      # calculada sobre o vetor de 24 horas inteiro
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

        # outputs [batch, 24] vs labels [batch, 24]: sem squeeze!
        outputs = regressor(inputs_seq, inputs_cal)
        loss = criterion(outputs, labels)

        loss.backward()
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
plt.title('Curvas de Aprendizado - Modelo Direto Multi-Horizonte')
plt.xlabel('Épocas')
plt.ylabel('Custo (HuberLoss sobre 24h)')
plt.legend()
plt.show()

# =========================================================================
# PREVISÃO CEGA DE 30 DIAS EM BLOCOS DE 24 HORAS
# =========================================================================
regressor.eval()

print(f"\nÚltimo instante conhecido (fim do treino): {indice_treino[-1]}")
print(f"Prevendo cegamente as próximas {HORIZONTE_MES} horas em blocos de {HORIZONTE}h...")

# Calendário futuro gerado só a partir de DATAS (nada da base de teste)
datas_futuras = pd.date_range(start=indice_treino[-1] + pd.Timedelta(hours=1),
                              periods=HORIZONTE_MES, freq='h')

cal_futuro = criar_caracteristicas_calendario(datas_futuras)
cal_futuro_norm = (cal_futuro - normalizador.mean_[1:]) / normalizador.scale_[1:]

# Janela inicial: últimas 72 horas 100% REAIS do treino
janela = matriz_treino_norm[-LOOKBACK:].copy()

previsoes_norm = []

with torch.no_grad():
    for bloco in range(HORIZONTE_MES // HORIZONTE):     # 30 blocos diários
        cal_bloco = cal_futuro_norm[bloco * HORIZONTE:(bloco + 1) * HORIZONTE]

        x_seq = torch.tensor(janela, dtype=torch.float32).unsqueeze(0).to(device)
        x_cal = torch.tensor(cal_bloco.flatten(), dtype=torch.float32).unsqueeze(0).to(device)

        pred_24h = regressor(x_seq, x_cal).squeeze(0).cpu().numpy()  # 24 horas de uma vez
        previsoes_norm.extend(pred_24h)

        # Realimenta o BLOCO inteiro: 30 realimentações no mês, não 720
        novas_linhas = np.column_stack([pred_24h, cal_bloco])
        janela = np.vstack((janela[HORIZONTE:], novas_linhas))

previsoes_norm = np.array(previsoes_norm)
previsoes_mw = previsoes_norm * normalizador.scale_[0] + normalizador.mean_[0]

# =========================================================================
# COMPARAÇÃO COM A REALIDADE (usada somente aqui)
# =========================================================================
carga_real = base['AEP_MW'].values[split:split + HORIZONTE_MES]
datas_reais = indice_teste[:HORIZONTE_MES]

assert (datas_reais == datas_futuras).all(), \
    "Timestamps previstos não batem com o dataset (buracos na série?)"

# Baselines cegos (também sem acesso ao mês real)
carga_treino = base['AEP_MW'].values[:split]
naive_diario = np.tile(carga_treino[-24:], HORIZONTE_MES // 24 + 1)[:HORIZONTE_MES]
naive_semanal = np.tile(carga_treino[-168:], HORIZONTE_MES // 168 + 1)[:HORIZONTE_MES]

def avaliar(nome, previsao):
    mae = mean_absolute_error(carga_real, previsao)
    mape = np.mean(np.abs((carga_real - previsao) / carga_real)) * 100
    print(f"{nome:<26}| MAE: {mae:8.2f} MW | MAPE: {mape:5.2f}%")
    return mae, mape

print("\n========= PREVISÃO CEGA DE 30 DIAS - MODELO DIRETO (MIMO) =========")
avaliar("LSTM direta (blocos 24h)", previsoes_mw)
avaliar("Naive diário (24h)", naive_diario)
avaliar("Naive semanal (168h)", naive_semanal)
print("====================================================================")

# =========================================================================
# GRÁFICO 1: O MÊS PREVISTO vs O QUE REALMENTE ACONTECEU
# =========================================================================
plt.figure(figsize=(15, 5))
plt.plot(datas_reais, carga_real, label='Real', linewidth=1)
plt.plot(datas_reais, previsoes_mw, label='LSTM direta (previsão cega)', linewidth=1)
plt.legend()
plt.title(f'Previsão Cega de 30 Dias (Direto Multi-Horizonte) — a partir de {indice_treino[-1]}')
plt.ylabel('Carga (MW)')
plt.show()

# =========================================================================
# GRÁFICO 2: DEGRADAÇÃO DO ERRO COM O HORIZONTE
# =========================================================================
erro_abs = np.abs(carga_real - previsoes_mw)
mae_por_dia = erro_abs.reshape(HORIZONTE_MES // 24, 24).mean(axis=1)

plt.figure(figsize=(12, 5))
plt.bar(range(1, len(mae_por_dia) + 1), mae_por_dia, color=color_pal[1])
plt.title('MAE por Dia de Horizonte - Modelo Direto (MIMO)')
plt.xlabel('Dias à frente')
plt.ylabel('MAE (MW)')
plt.show()

# =========================================================================
# GRÁFICO 3: ZOOM NA PRIMEIRA SEMANA
# =========================================================================
plt.figure(figsize=(15, 5))
plt.plot(datas_reais[:168], carga_real[:168], label='Real', linewidth=1.5)
plt.plot(datas_reais[:168], previsoes_mw[:168], label='LSTM direta (previsão cega)', linewidth=1.5)
plt.legend()
plt.title('Zoom: Primeira Semana da Previsão Cega (Direto Multi-Horizonte)')
plt.ylabel('Carga (MW)')
plt.show()

# =========================================================================
# PERSISTÊNCIA DO MODELO (PESOS + SCALER)
# =========================================================================
torch.save(regressor.state_dict(), "modelo_LSTM_direto.pth")
joblib.dump(normalizador, "normalizador_LSTM_direto.joblib")
print("\nModelo e scaler salvos: modelo_LSTM_direto.pth + normalizador_LSTM_direto.joblib")
