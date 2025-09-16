 # Projeto Perceptron: Portas Lógicas com Python e NumPy

  Este projeto é uma implementação do zero do algoritmo Perceptron, utilizando apenas Python e NumPy. O
  objetivo é demonstrar na prática os conceitos fundamentais de uma rede neural, como aprendizado
  supervisionado, ajuste de pesos e classificação binária, aplicando o modelo para resolver portas lógicas
  (AND, OR).

  ---

  ###  Sobre o Projeto

  Desenvolvido como um estudo prático de Inteligência Artificial, este repositório documenta a evolução de
  um Perceptron simples para uma versão mais robusta e escalável. A implementação foi feita de forma
  incremental para isolar e entender cada componente do algoritmo.

  ###  Conceitos Abordados

  - Algoritmo Perceptron: Estrutura do modelo, incluindo a soma ponderada das entradas e a função do bias.
  - Funções de Ativação: Aplicação e análise comparativa das funções Sigmoid e Degrau (Step Function).
  - Processo de Treinamento: Implementação da regra de aprendizado, onde os pesos são ajustados
  iterativamente com base no erro da previsão.
  - Ajuste de Hiperparâmetros: Análise prática do impacto da taxa de aprendizado (learning rate) e do número
   de épocas (epochs) na convergência do modelo.
  - Vetorização com NumPy: Otimização do código para uma versão genérica e eficiente, utilizando operações
  vetoriais em vez de loops.

  ###  Estrutura do Repositório

  - `perceptron_or.py`: Primeira implementação, focada em resolver a porta lógica OR com a função Sigmoid.
  - `perceptron_and.py`: Adaptação do código base para resolver a porta lógica AND, demonstrando a
  flexibilidade do modelo.
  - `perceptron_degrau.py`: Versão alternativa que utiliza a clássica função Degrau como ativação, para fins
   de comparação.
  - `perceptron_generico.py`: Evolução final do projeto. Um Perceptron escalável que funciona para N
  entradas, utilizando vetorização para maior eficiência e clareza.

  ###  Como Executar

  Pré-requisitos:
  - Python 3.x
  - NumPy

  `bash
  # 1. Clone o repositório
  git clone https://github.com/Humberto-Faculdade/Perceptron

  # 2. Navegue até a pasta do projeto
  cd Perceptron

  # 3. Instale a dependência
  pip install numpy

  # 4. Execute qualquer um dos scripts
  python perceptron_and.py
  # ou
  python perceptron_generico.py

  `

  ###  Análise e Resultados

  Impacto da Taxa de Aprendizado:
  - Uma taxa muito alta (> 1.0) pode fazer o modelo divergir, com o erro oscilando sem nunca encontrar o
  ponto ideal.
  - Uma taxa muito baixa (< 0.01) torna o aprendizado lento, exigindo um número excessivo de épocas.
  - O valor de 0.1 demonstrou ser um ponto de equilíbrio ideal entre velocidade e estabilidade para este
  problema.

  Função de Ativação (Degrau vs. Sigmoid):
  Ambas as funções foram eficazes para resolver os problemas propostos. A principal diferença notada foi na
  natureza do erro: a Sigmoid fornece um erro gradual (o quão "longe" a previsão estava), enquanto a Degrau
  apenas informa se a previsão estava "certa ou errada", tornando o ajuste menos granular.

  > A Limitação Fundamental do Perceptron
  > O estudo prático confirmou a principal limitação do modelo: sua incapacidade de resolver problemas que
  não são linearmente separáveis, como a porta XOR. Para essa tarefa, seria necessária uma arquitetura mais
  complexa, como uma Rede Neural de Múltiplas Camadas (Multi-Layer Perceptron).

  ###  Evolução: Perceptron Genérico e Vetorizado

  A versão final (perceptron_generico.py) foi refatorada para usar um vetor de pesos em vez de variáveis
  nomeadas (w1, w2). Essa abordagem traz duas grandes vantagens:

  1.  Eficiência: Utiliza o produto escalar do NumPy (np.dot) para calcular a soma ponderada de uma só vez,
  o que é significativamente mais rápido que um loop for.
  2.  Escalabilidade: O código se torna agnóstico ao número de entradas, funcionando para qualquer dimensão
  sem necessidade de alterações na lógica da classe.
  `
