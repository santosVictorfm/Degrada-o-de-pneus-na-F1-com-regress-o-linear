# Bibliotecas:
# Biblioteca da F1: baixa as sessões, voltas e telemetria
import fastf1

# Manipulação dos dados
import pandas as pd
import numpy as np

# Gráficos
import matplotlib.pyplot as plt

# Modelo preditivo e métricas
from sklearn import linear_model  # Regressão linear
from sklearn.metrics import mean_absolute_error, r2_score  # Erro médio em segundos e R²

# Deixa a saída mais limpa
import warnings
warnings.filterwarnings("ignore")

# Cache: guarda os dados baixados para não baixar de novo a cada execução
fastf1.Cache.enable_cache('cache')


# Função que prepara uma corrida inteira
# V: assim não precisamos repetir o código para cada etapa
def preparar_corrida(ano, etapa):

    # Vamos separar nossa constante onde vamos definir o Ano da temporada, Etapa (Circuito) e a Corrida ('R' = Race).
    # Podemos trocar o 'R' por 'Q' = Classificação, 'S' = Sprint e FP1, FP2, FP3 = Treinos livres
    sessao = fastf1.get_session(ano, etapa, 'R')

    # Vamos carregar as variáveis de telemetria, clima e mensagens
    sessao.load(telemetry = True, weather = True, messages = True)

    # Começando com a variável Clima
    clima = sessao.weather_data.sort_values('Time')

    # Vamos deixar o horário das voltas e do Clima o mais juntos possível
    # Tiramos as voltas sem horário, porque elas não conseguem ser ligadas ao clima
    voltas = sessao.laps.dropna(subset = ['Time']).sort_values('Time')

    # Para cada volta pega o horário do clima mais próximo
    voltas = pd.merge_asof(
        voltas,
        clima[['Time', 'AirTemp', 'TrackTemp', 'Humidity', 'Rainfall']], # Duplo colchete porque são várias colunas
        on = 'Time', # o pandas procura a leitura de clima cujo 'Time' corresponde ao da volta
        direction = 'nearest' # pega a leitura mais próxima, seja ela anterior ou posterior ao fim da volta
    )

    # Telemetria (onde mais pode dar erro no código)
    # Ela é o que mede velocidade, acelerador e freio
    # O iterlaps() só existe no objeto original (sessao.laps), por isso o loop roda nele
    resumos = [] # Cria uma lista vazia pra cada volta ir guardando nela
    for _, volta in sessao.laps.iterlaps():
        try:
            tel = volta.get_car_data()
        except Exception:
            continue # pula voltas sem dados de telemetria

        resumos.append({
            'Driver': volta['Driver'],
            'LapNumber': volta['LapNumber'],
            'VelMedia': tel['Speed'].mean(),
            'VelMax': tel['Speed'].max(),
            'AcelMedia': tel['Throttle'].mean(),
            'FreioPct': tel['Brake'].mean() * 100, # *100 pq o número é em porcentagem
        })
    telemetria_volta = pd.DataFrame(resumos)

    # Juntando telemetria a voltas
    voltas = voltas.merge(telemetria_volta, on = ['Driver', 'LapNumber'], how = 'left')

    # Removendo as voltas que não apresentam ritmo normal
    voltas = voltas[voltas['PitInTime'].isna() & voltas['PitOutTime'].isna()] # tira voltas de pit stop
    voltas = voltas[voltas['LapNumber'] > 1]                                  # tira a primeira volta (largada)
    voltas = voltas[voltas['IsAccurate'] == True].copy()                      # mantém só voltas confiáveis

    # Marcar as voltas sob safety car ou VSC
    # A coluna TrackStatus traz códigos numéricos: 4 é safety car e 6 ou 7 são VSC
    voltas['SafetyCar'] = voltas['TrackStatus'].astype(str).str.contains('4|6|7').astype(int)

    # Criar o alvo: o tempo da volta em segundos
    voltas['TempoSegundos'] = voltas['LapTime'].dt.total_seconds()

    # Guarda o nome da corrida, pra gente separar treino e teste depois
    voltas['GP'] = sessao.event['EventName']

    return voltas


# Agora vamos juntar as corridas em uma tabela só
# 1 = Bahrein, 5 = China, 10 = Espanha, 16 = Monza (Itália)
# Pode trocar as etapas. Quanto mais corridas, melhor o modelo aprende
etapas = [1, 5, 10, 16]
tabela = pd.concat([preparar_corrida(2024, e) for e in etapas], ignore_index = True)

# Tirando as voltas de safety car, porque elas andam mais devagar por regra e não pelo pneu
tabela = tabela[tabela['SafetyCar'] == 0].dropna(subset = ['Compound']).copy()

# Transformar pneus em número
# O modelo não entende texto, então cada composto vira uma coluna com 0 ou 1
pneus = pd.get_dummies(tabela['Compound'], prefix = 'Pneu').astype(int)
tabela = pd.concat([tabela, pneus], axis = 1)

# Mostra quantas voltas sobraram de cada corrida
print(tabela['GP'].value_counts())


# Variáveis do modelo: só o que já era conhecido antes da volta
# A telemetria não entra aqui, porque ela descreve a própria volta
features = ['TyreLife', 'LapNumber'] + [c for c in tabela.columns if c.startswith('Pneu_')]

# Tira as linhas que ficaram com algum valor vazio nessas colunas
tabela = tabela.dropna(subset = features + ['TempoSegundos'])

# Mediana de cada piloto dentro da própria corrida: o ritmo dele naquele GP
tabela['MedianaPiloto'] = tabela.groupby(['GP', 'Driver'])['TempoSegundos'].transform('median')

# Alvo novo: quanto a volta ficou acima (+) ou abaixo (-) do ritmo normal do piloto naquela corrida
tabela['DiferencaTempo'] = tabela['TempoSegundos'] - tabela['MedianaPiloto']

# Separando treino e teste por corrida
# A última corrida da lista vira o teste
ultimo_gp = tabela['GP'].unique()[-1]

treino = tabela[tabela['GP'] != ultimo_gp]
teste = tabela[tabela['GP'] == ultimo_gp]

X_treino, y_treino = treino[features], treino['DiferencaTempo']
X_teste, y_teste = teste[features], teste['DiferencaTempo']


# Vamos treinar com a Regressão Linear
lr = linear_model.LinearRegression()  # V: variável de regressão linear
lr.fit(X_treino, y_treino) # V: ".fit()" é usado para treinar
print(pd.Series(lr.coef_, index = features))           
predicao = lr.predict(X_teste)        # Previsão do tempo das voltas do teste

# Referência simples: prever sempre a média dos tempos de treino
# Se o modelo não ganhar dessa média, ele não está aprendendo nada útil
referencia = np.full(len(y_teste), y_treino.mean())

# Métricas: MAE é o erro médio em segundos, e R² mostra o quanto o modelo explica
print(f"Erro médio do modelo: {mean_absolute_error(y_teste, predicao):.2f} s")
print(f"Erro médio da referência: {mean_absolute_error(y_teste, referencia):.2f} s")
print(f"R² do modelo: {r2_score(y_teste, predicao):.4f}")

# Testando cada corrida como teste, uma de cada vez
resultados = []

for gp in tabela['GP'].unique():
    # A corrida da vez vira o teste, e as outras viram treino
    treino = tabela[tabela['GP'] != gp]
    teste = tabela[tabela['GP'] == gp]

    # Treina a regressão linear sem a corrida do teste
    lr = linear_model.LinearRegression()
    lr.fit(treino[features], treino['DiferencaTempo'])
    predicao = lr.predict(teste[features])

    # Referência: prever a média do treino
    referencia = np.full(len(teste), treino['DiferencaTempo'].mean())

    # Guarda os erros dessa corrida
    resultados.append({
        'Corrida (teste)': gp,
        'Erro modelo (s)': mean_absolute_error(teste['DiferencaTempo'], predicao),
        'Erro referência (s)': mean_absolute_error(teste['DiferencaTempo'], referencia),
        'R²': r2_score(teste['DiferencaTempo'], predicao),
    })

# Mostra a tabela com uma linha por corrida
print(pd.DataFrame(resultados).round(2))


# Modelo com todas as voltas, só para descobrir quanto cada volta da corrida pesa no tempo
lr_ajuste = linear_model.LinearRegression()
lr_ajuste.fit(tabela[features], tabela['DiferencaTempo'])

# Peso do número da volta (efeito do combustível) no modelo
peso_volta = lr_ajuste.coef_[features.index('LapNumber')]

# Tira o efeito da volta da corrida do alvo, deixando só o efeito do pneu
tabela['DiferencaAjustada'] = tabela['DiferencaTempo'] - peso_volta * (tabela['LapNumber'] - tabela['LapNumber'].mean())

# Gráfico
# Média da diferença de tempo por idade do pneu, separada por composto
degradacao = tabela.groupby(['Compound', 'TyreLife'])['DiferencaAjustada'].agg(['mean', 'count']).reset_index()

# Só mantém idades com pelo menos 10 voltas, para a média não ficar instável
degradacao = degradacao[degradacao['count'] >= 10]

plt.figure(figsize = (10, 6))
plt.ylabel('Diferença ajustada pela volta da corrida (s)')

# Uma linha para cada composto
for composto in degradacao['Compound'].unique():
    dados_composto = degradacao[degradacao['Compound'] == composto]
    plt.plot(dados_composto['TyreLife'], dados_composto['mean'], marker = 'o', label = composto)

# Linha do zero: o ritmo normal do piloto
plt.axhline(0, color = 'gray', linestyle = '--')

plt.title('Degradação do pneu: diferença de tempo por idade do pneu')
plt.xlabel('Idade do pneu (voltas)')
plt.legend()
plt.grid(alpha = 0.3)
plt.show()

# Passando para planilhas
# Tabela de voltas: só as colunas que vamos usar no dashboard
voltas_excel = tabela[['GP', 'Driver', 'LapNumber', 'TyreLife', 'Compound',
                       'TempoSegundos', 'DiferencaTempo', 'DiferencaAjustada']].copy()

# Tabela de coeficientes do modelo treinado com todas as corridas
coeficientes = pd.DataFrame({
    'Variável': features,
    'Coeficiente (s)': lr_ajuste.coef_
})

# Cada tabela vira uma aba do mesmo arquivo
with pd.ExcelWriter("f1_dashboard.xlsx") as writer:
    voltas_excel.to_excel(writer, sheet_name = "Voltas", index = False)
    degradacao.to_excel(writer, sheet_name = "Degradação", index = False)
    pd.DataFrame(resultados).to_excel(writer, sheet_name = "Resultados", index = False)
    coeficientes.to_excel(writer, sheet_name = "Coeficientes", index = False)