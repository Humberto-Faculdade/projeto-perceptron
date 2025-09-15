# perceptron_degrau.py
# Versão do Perceptron que utiliza a função de ativação Degrau.

import numpy as np

class Perceptron:
    def __init__(self):
        self.w1 = None
        self.w2 = None
        self.bias = None

    def _step_function(self, x):
        """Função de ativação Degrau"""
        return 1 if x >= 0 else 0

    def train(self, inputs, outputs, learning_rate=0.1, epochs=100):
        rng = np.random.default_rng(42)
        self.w1 = rng.uniform(-1, 1)
        self.w2 = rng.uniform(-1, 1)
        self.bias = rng.uniform(-1, 1)

        print("Treinando com a Função Degrau para a porta AND...")
        print(f"Pesos iniciais: w1={self.w1:.4f}, w2={self.w2:.4f}, bias={self.bias:.4f}")

        for _ in range(epochs):
            for j in range(len(inputs)):
                weighted_sum = self.w1 * inputs[j][0] + self.w2 * inputs[j][1] + self.bias
                prediction = self._step_function(weighted_sum)
                error = outputs[j][0] - prediction
                
                self.w1 += learning_rate * error * inputs[j][0]
                self.w2 += learning_rate * error * inputs[j][1]
                self.bias += learning_rate * error
        
        print("Treinamento concluído!")
        print(f"Pesos finais: w1={self.w1:.4f}, w2={self.w2:.4f}, bias={self.bias:.4f}\n")

    def predict(self, x1, x2):
        weighted_sum = (x1 * self.w1) + (x2 * self.w2) + self.bias
        return self._step_function(weighted_sum)

if __name__ == '__main__':
    inputs = [[0,0], [0,1], [1,0], [1,1]]
    outputs = [[0], [0], [0], [1]] # Testando com a porta AND

    perceptron_step = Perceptron()
    perceptron_step.train(inputs=inputs, outputs=outputs)

    print("Testando o Perceptron (Função Degrau) treinado para a porta AND:")
    print(f"0 AND 0 -> {perceptron_step.predict(0, 0)}") # Esperado: 0
    print(f"0 AND 1 -> {perceptron_step.predict(0, 1)}") # Esperado: 0
    print(f"1 AND 0 -> {perceptron_step.predict(1, 0)}") # Esperado: 0
    print(f"1 AND 1 -> {perceptron_step.predict(1, 1)}") # Esperado: 1