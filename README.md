Projeto Perceptron: Aprendendo Portas Lógicas
---
Sobre o Projeto
Este projeto representa meu estudo prático sobre a unidade fundamental de uma rede neural: o Perceptron. Desenvolvido como parte dos estudos da disciplina de Inteligência Artificial, o objetivo foi implementar um Perceptron do zero, usando apenas Python e NumPy, para entender na prática como funciona o processo de aprendizado, ajuste de pesos e classificação binária.

Comecei com a tarefa de ensinar o modelo a reconhecer portas lógicas simples (OR, AND) e evoluí a implementação para uma versão mais robusta e escalável.
---
 Conceitos Abordados
Algoritmo Perceptron: Implementação da estrutura, incluindo a soma ponderada das entradas e o papel do bias.

Funções de Ativação: Estudo e aplicação das funções Sigmoid e Degrau (Step Function).

Processo de Treinamento: Entendimento da regra de aprendizado (Gradient Descent simplificado), onde os pesos são ajustados com base no erro.

Hiperparâmetros: Análise prática do impacto da taxa de aprendizado (learning_rate) e do número de épocas (epochs) na convergência do modelo.

Vetorização com NumPy: Otimização do código para uma versão genérica, utilizando operações vetoriais para maior eficiência.
---
 Estrutura do Repositório
O projeto foi organizado de forma incremental para demonstrar cada etapa do aprendizado:

perceptron_or.py: Primeira implementação, focada em resolver a porta lógica OR com a função Sigmoid.

perceptron_and.py: Pequena adaptação do código base para resolver a porta lógica AND, demonstrando a flexibilidade do modelo.

perceptron_degrau.py: Versão alternativa que utiliza a clássica função Degrau como ativação, comparando seu comportamento com a Sigmoid.

perceptron_generico.py: A evolução final do projeto. Um Perceptron escalável que funciona para N entradas, utilizando vetorização para ser mais eficiente e limpo.
---
 Como Executar
Para executar os testes, basta ter Python e NumPy instalados.

Bash

# 1. Clone o repositório
git clone https://github.com/Humberto-Faculdade/Perceptron

# 2. Navegue até a pasta
cd NomeDoSeuRepositorio

# 3. Instale a única dependência
pip install numpy

# 4. Execute qualquer um dos scripts
python perceptron_and.py
# ou
python perceptron_generico.py
---
 Análises e Resultados
Neste projeto, não me contentei apenas em implementar o código. Fiz questão de experimentar com os parâmetros para entender o comportamento do Perceptron.

Taxa de Aprendizado: Percebi que uma taxa muito alta (acima de 1.0) pode fazer o modelo "pular" o ponto ideal de convergência, resultando em um erro instável. Uma taxa muito baixa (como 0.001) torna o aprendizado extremamente lento, exigindo muito mais épocas para chegar ao mesmo resultado. O valor de 0.1 se mostrou um ótimo equilíbrio.

Função de Ativação (Degrau vs. Sigmoid): Para problemas simples e linearmente separáveis como AND e OR, ambas as funções chegaram ao resultado correto. A principal diferença que notei foi na "suavidade" do aprendizado. A Sigmoid fornece um erro gradual, que informa o quão "longe" a previsão estava, enquanto a Degrau apenas informa se estava "certo ou errado".

A Limitação do Perceptron: Um ponto importante que o estudo prático deixou claro foi a limitação do Perceptron simples. Ele é incapaz de resolver problemas que não são linearmente separáveis, como a famosa porta XOR (OU Exclusivo). Para isso, seria necessária uma rede com mais camadas (Multi-Layer Perceptron).
---
 Evolução: O Perceptron Genérico
Para solidificar o conhecimento, decidi refatorar o código para uma versão genérica (perceptron_generico.py). Em vez de pesos nomeados (w1, w2), ele usa um vetor de pesos. Isso traz duas grandes vantagens:

Eficiência: Utiliza o np.dot (produto escalar) do NumPy para calcular a soma ponderada de uma só vez, o que é muito mais rápido que um loop.

Escalabilidade: O código agora funciona para qualquer número de entradas sem precisar de nenhuma alteração na classe.

