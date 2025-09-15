# perceptron_generico.py
# Implementação genérica do Perceptron para N entradas.

import numpy as np

class GenericPerceptron:
    def __init__(self, num_inputs):
        # Inicializa pesos para cada entrada + 1 para o bias, com valores entre -1 e 1 usando Generator
        rng = np.random.default_rng(42)
        self.weights = rng.uniform(-1, 1, num_inputs + 1)
        print(f"Perceptron genérico criado para {num_inputs} entradas.")
        print(f"Pesos Iniciais (incluindo bias): {self.weights}")

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def train(self, inputs, outputs, learning_rate=0.1, epochs=100):
        for _ in range(epochs):
            for i in range(len(inputs)):
                # Adiciona o valor 1 ao final da entrada para multiplicar pelo peso do bias
                current_input = np.append(inputs[i], 1)
                
                # Usa produto escalar para a soma ponderada
                weighted_sum = np.dot(current_input, self.weights)
                prediction = self._sigmoid(weighted_sum)
                
                error = outputs[i][0] - prediction
                
                # Atualiza todos os pesos de uma vez usando operações vetoriais
                self.weights += learning_rate * error * current_input
        
        print("Treinamento concluído!")
        print(f"Pesos Finais (incluindo bias): {self.weights}\n")

    def predict(self, input_vector):
        current_input = np.append(input_vector, 1)
        weighted_sum = np.dot(current_input, self.weights)
        prediction = self._sigmoid(weighted_sum)
        return 1 if prediction > 0.5 else 0

if __name__ == '__main__':
    # Exemplo com a porta AND de 3 entradas
    inputs_3d = [[0,0,0], [0,0,1], [0,1,0], [0,1,1],
                [1,0,0], [1,0,1], [1,1,0], [1,1,1]]
    
    # Saída para a porta AND de 3 entradas
    outputs_3d = [[0], [0], [0], [0], [0], [0], [0], [1]]
    
    # Cria o Perceptron especificando o número de entradas
    perceptron_3d = GenericPerceptron(num_inputs=3)
    
    perceptron_3d.train(inputs_3d, outputs_3d)
    
    # Testa o modelo treinado
    print("Testando Perceptron com 3 entradas para porta AND:")
    for i in range(len(inputs_3d)):
        prediction = perceptron_3d.predict(inputs_3d[i])
        print(f"Input: {inputs_3d[i]} -> Output: {prediction} (Esperado: {outputs_3d[i][0]})")