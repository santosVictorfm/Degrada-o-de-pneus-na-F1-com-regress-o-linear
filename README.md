Degradação de pneus na F1 com regressão linear

Projeto de ML que estima quanto cada volta perde de tempo por causa da idade do pneu. Os dados vêm da biblioteca fastf1.

O que o projeto faz
Baixa as corridas de 2024 de Bahrein, China, Espanha e Itália.
Junta cada volta com o clima (temperatura, umidade e chuva) e com a telemetria (velocidade, acelerador e freio).
Tira voltas de pit stop, a primeira volta, voltas com Safety Car ou VSC e voltas que o fastf1 marca como não confiáveis.
Treina uma regressão linear e compara com uma referência simples.
Gera um gráfico de degradação por composto.
Alvo

O tempo da volta depende muito do circuito e do piloto, então o modelo não prevê o tempo absoluto. O alvo é a diferença entre o tempo da volta e a mediana do próprio piloto naquela corrida:

DiferencaTempo = TempoSegundos - mediana do piloto no GP

Assim o modelo mede se a volta ficou acima ou abaixo do ritmo normal daquele piloto.

Limitação: a mediana usa todas as voltas da corrida, inclusive as do teste. Isso serve para explicar a degradação, mas não para prever o tempo de uma volta antes dela acontecer.

Variáveis
TyreLife: quantas voltas o pneu já rodou
LapNumber: número da volta na corrida (pega o efeito da queima de combustível)
Pneu_HARD, Pneu_MEDIUM, Pneu_SOFT: composto, em 0 ou 1

Clima e telemetria ficaram fora do modelo. A temperatura da pista é a mesma para a corrida inteira. Com só algumas corridas, o modelo aprendia a diferença entre uma corrida e outra, e não o efeito do pneu.

Resultados

Cada corrida foi usada uma vez como teste, com o modelo treinado nas outras três:

Corrida (teste)	Erro do modelo (s)	Erro da referência (s)	R²
Bahrein	           0,40	                    0,91	        0,74
China	           0,48	                    0,81	        0,62
Espanha	           0,49	                    0,90	        0,53
Itália	           0,58	                    0,78	        0,41

A referência prevê a média do treino. O modelo teve erro menor em todas as corridas, entre 26% e 56% a menos.

Coeficientes do modelo treinado com Bahrein, China e Espanha:

TyreLife: +0,088 s por volta
LapNumber: -0,062 s por volta
Gráfico de degradação

O gráfico tira o efeito da volta da corrida antes de mostrar a idade do pneu. As três linhas sobem com a idade, por volta de 0,08 s a cada volta de pneu, o que bate com o coeficiente do TyreLife.

Acima de 25 voltas há poucos pontos, e a curva oscila.

Limitações
São só quatro corridas, todas de 2024.
Acima de 25 voltas há poucas amostras.
O modelo é linear. Efeitos de tráfego, estratégia e combustível que não sejam lineares ficam de fora.
Como rodar
Instale as bibliotecas:
pip install fastf1 pandas numpy matplotlib scikit-learn openpyxl
Crie uma pasta cache ao lado do main.py. O fastf1 guarda ali os dados baixados.
Rode o main.py. A primeira execução é lenta, porque baixa os dados das corridas.

Testado com Python 3.12 e fastf1 3.10.0.
