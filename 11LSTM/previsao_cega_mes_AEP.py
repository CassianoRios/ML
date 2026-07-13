# =========================================================================
# PREVISÃO CEGA DE 1 MÊS NO FUTURO (720 HORAS) - LSTM RECURSIVA - AEP
# =========================================================================
# Diferente da avaliação walk-forward (previsao_carga_AEP.py), aqui o modelo
# NUNCA enxerga as medições reais do mês previsto. A estratégia é RECURSIVA:
#
#   1. Partimos apenas das últimas LOOKBACK horas REAIS do treino;
#   2. Prevemos a hora seguinte;
#   3. A previsão é REALIMENTADA na janela como se fosse a medição daquela
#      hora, e o processo se repete por 720 passos (30 dias).
#
# A única informação "do futuro" utilizada é o CALENDÁRIO (hora, dia da
# semana, mês...), que é conhecido de antemão para qualquer data — não é
# vazamento. Os valores reais do mês só aparecem na COMPARAÇÃO final.
#
# AVISO IMPORTANTE: em previsão recursiva o erro se ACUMULA — cada previsão
# imperfeita contamina as seguintes. É esperado que o erro cresça com o
# horizonte e fique muito acima do erro de 1 hora à frente. O gráfico de
# "MAE por dia de horizonte" no final mostra exatamente essa degradação.
#
# PRÉ-REQUISITO: rode antes o previsao_carga_AEP.py, que salva os arquivos
#   - melhor_modelo_LSTM2.pth      (pesos da rede)
#   - normalizador_LSTM2.joblib    (scaler ajustado no treino)

import os

import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error

import torch
from torch import nn

# =========================================================================
# CONFIGURAÇÕES GERAIS (devem ser IDÊNTICAS às do script de treinamento!)
# =========================================================================
CAMINHO_CSV = os.getenv('AEP_CSV', 'AEP_hourly.csv')
CAMINHO_MODELO = os.getenv('AEP_MODELO', 'melhor_modelo_LSTM2.pth')
CAMINHO_SCALER = os.getenv('AEP_SCALER', 'normalizador_LSTM2.joblib')

LOOKBACK = 72
HORIZONTE = 720      # 720 horas = 30 dias de previsão cega
HIDDEN_SIZE = 128
NUM_LAYERS = 2
FC_SIZE = 32
DROPOUT = 0.25

color_pal = sns.color_palette()
plt.style.use('fivethirtyeight')

# =========================================================================
# CARREGAMENTO E PREPARAÇÃO DA BASE (mesmo pipeline do treinamento)
# =========================================================================
base = pd.read_csv(CAMINHO_CSV)
base = base.set_index('Datetime')
base.index = pd.to_datetime(base.index)
base = base.sort_index()
base = base[~base.index.duplicated(keep='first')]

def criar_caracteristicas_calendario(indice):
    """Gera as 8 features cíclicas de calendário para qualquer DatetimeIndex.

    Funciona tanto para datas do dataset quanto para datas FUTURAS
    inexistentes na base — o calendário é sempre conhecido de antemão.
    """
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

# Ordem das colunas idêntica à lista `features` do script de treinamento:
# [AEP_MW, hora_sin, hora_cos, diadasemana_sin, diadasemana_cos,
#  mes_sin, mes_cos, diadoano_sin, diadoano_cos]
cal = criar_caracteristicas_calendario(base.index)
matriz = np.column_stack([base['AEP_MW'].values, cal])

# Mesmo holdout cronológico 80/20 do treinamento: o "presente" é o fim do
# treino e o mês cego a ser previsto é o início do período de teste
split = int(len(base) * 0.8)
matriz_treino = matriz[:split]
indice_treino = base.index[:split]
indice_teste = base.index[split:]

# =========================================================================
# CARREGAMENTO DO SCALER E DO MODELO TREINADO
# =========================================================================
normalizador = joblib.load(CAMINHO_SCALER)
matriz_treino_norm = normalizador.transform(matriz_treino)

class RegressorLSTM(nn.Module):
    """Mesma arquitetura do script de treinamento (obrigatório para carregar os pesos)."""
    def __init__(self, input_dim, cal_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim,
                            hidden_size=HIDDEN_SIZE,
                            num_layers=NUM_LAYERS,
                            dropout=DROPOUT,
                            batch_first=True)
        self.dropout = nn.Dropout(DROPOUT)
        self.fc1 = nn.Linear(HIDDEN_SIZE + cal_dim, FC_SIZE)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(FC_SIZE, 1)

    def forward(self, x_seq, x_cal):
        out, _ = self.lstm(x_seq)
        out = out[:, -1, :]
        out = torch.cat([out, x_cal], dim=1)
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        return self.fc2(out)

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

num_features = matriz.shape[1]          # 9 (carga + 8 de calendário)
num_cal = num_features - 1              # 8

regressor = RegressorLSTM(input_dim=num_features, cal_dim=num_cal)
regressor.load_state_dict(torch.load(CAMINHO_MODELO, map_location=device))
regressor.to(device)
regressor.eval()

print(f"Modelo carregado de '{CAMINHO_MODELO}' | Scaler carregado de '{CAMINHO_SCALER}'")
print(f"Último instante conhecido (fim do treino): {indice_treino[-1]}")
print(f"Prevendo cegamente as próximas {HORIZONTE} horas ({HORIZONTE // 24} dias)...")

# =========================================================================
# CALENDÁRIO FUTURO NORMALIZADO
# =========================================================================
# Os timestamps do mês futuro são gerados a partir do último instante do
# treino — NÃO lemos nada da base de teste aqui, apenas datas.
datas_futuras = pd.date_range(start=indice_treino[-1] + pd.Timedelta(hours=1),
                              periods=HORIZONTE, freq='h')

cal_futuro = criar_caracteristicas_calendario(datas_futuras)

# Normaliza o calendário futuro com as MESMAS balizas do treino.
# StandardScaler opera coluna a coluna: (x - média) / desvio.
# As colunas de calendário são as de índice 1 a 8 do scaler.
cal_futuro_norm = (cal_futuro - normalizador.mean_[1:]) / normalizador.scale_[1:]

# =========================================================================
# PREVISÃO RECURSIVA (AUTOREGRESSIVA)
# =========================================================================
# A janela começa com as últimas LOOKBACK horas 100% REAIS do treino e vai
# sendo deslizada: a cada passo, a linha mais antiga sai e entra uma linha
# nova composta pela PREVISÃO (no lugar da carga real, que é desconhecida)
# + o calendário daquela hora futura.
janela = matriz_treino_norm[-LOOKBACK:].copy()

previsoes_norm = []

with torch.no_grad():
    for t in range(HORIZONTE):
        x_seq = torch.tensor(janela, dtype=torch.float32).unsqueeze(0).to(device)
        x_cal = torch.tensor(cal_futuro_norm[t], dtype=torch.float32).unsqueeze(0).to(device)

        pred = regressor(x_seq, x_cal).squeeze(-1).item()
        previsoes_norm.append(pred)

        # Constrói a linha "fictícia" da hora recém-prevista e desliza a janela
        nova_linha = np.concatenate(([pred], cal_futuro_norm[t]))
        janela = np.vstack((janela[1:], nova_linha))

previsoes_norm = np.array(previsoes_norm)

# Reversão da normalização da coluna de carga (coluna 0 do scaler)
previsoes_mw = previsoes_norm * normalizador.scale_[0] + normalizador.mean_[0]

# =========================================================================
# COMPARAÇÃO COM A REALIDADE (usada SOMENTE aqui, após a previsão pronta)
# =========================================================================
carga_real = base['AEP_MW'].values[split:split + HORIZONTE]
datas_reais = indice_teste[:HORIZONTE]

assert (datas_reais == datas_futuras).all(), \
    "Timestamps previstos não batem com o dataset (buracos na série?)"

# ---------------- BASELINES CEGOS (também sem acesso ao mês real) --------
carga_treino = base['AEP_MW'].values[:split]

# Sazonal diário: repete as últimas 24h conhecidas por 30 dias
naive_diario = np.tile(carga_treino[-24:], HORIZONTE // 24 + 1)[:HORIZONTE]

# Sazonal semanal: repete as últimas 168h conhecidas (captura fim de semana)
naive_semanal = np.tile(carga_treino[-168:], HORIZONTE // 168 + 1)[:HORIZONTE]

def avaliar(nome, previsao):
    mae = mean_absolute_error(carga_real, previsao)
    mape = np.mean(np.abs((carga_real - previsao) / carga_real)) * 100
    print(f"{nome:<22}| MAE: {mae:8.2f} MW | MAPE: {mape:5.2f}%")
    return mae, mape

print("\n============ PREVISÃO CEGA DE 30 DIAS - RESULTADOS ============")
mae_lstm, mape_lstm = avaliar("LSTM recursiva", previsoes_mw)
avaliar("Naive diário (24h)", naive_diario)
avaliar("Naive semanal (168h)", naive_semanal)
print("================================================================")

# =========================================================================
# GRÁFICO 1: O MÊS PREVISTO vs O QUE REALMENTE ACONTECEU
# =========================================================================
plt.figure(figsize=(15, 5))
plt.plot(datas_reais, carga_real, label='Real', linewidth=1)
plt.plot(datas_reais, previsoes_mw, label='LSTM (previsão cega)', linewidth=1)
plt.legend()
plt.title(f'Previsão Cega de {HORIZONTE // 24} Dias — a partir de {indice_treino[-1]}')
plt.ylabel('Carga (MW)')
plt.show()

# =========================================================================
# GRÁFICO 2: DEGRADAÇÃO DO ERRO COM O HORIZONTE
# =========================================================================
# Mostra o acúmulo de erro da estratégia recursiva: o MAE do 1º dia tende a
# ser bem menor que o do 30º dia.
erro_abs = np.abs(carga_real - previsoes_mw)
mae_por_dia = erro_abs.reshape(HORIZONTE // 24, 24).mean(axis=1)

plt.figure(figsize=(12, 5))
plt.bar(range(1, len(mae_por_dia) + 1), mae_por_dia, color=color_pal[1])
plt.title('MAE por Dia de Horizonte (acúmulo de erro da previsão recursiva)')
plt.xlabel('Dias à frente')
plt.ylabel('MAE (MW)')
plt.show()

# =========================================================================
# GRÁFICO 3: ZOOM NA PRIMEIRA SEMANA
# =========================================================================
plt.figure(figsize=(15, 5))
plt.plot(datas_reais[:168], carga_real[:168], label='Real', linewidth=1.5)
plt.plot(datas_reais[:168], previsoes_mw[:168], label='LSTM (previsão cega)', linewidth=1.5)
plt.legend()
plt.title('Zoom: Primeira Semana da Previsão Cega')
plt.ylabel('Carga (MW)')
plt.show()
