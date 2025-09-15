# perceptron_or.py
# Implementação base do Perceptron para a porta lógica OR.

import numpy as np

class Perceptron:
    def __init__(self):
        self.w1 = 0
        self.w2 = 0
        self.bias = 0

    def _step_function(self, x):
        """Função de ativação degrau"""
        return 1 if x >= 0 else 0

    def train(self, inputs, outputs, learning_rate=0.1, epochs=100):
        print("Treinando para a porta OR...")
        print(f"Pesos iniciais: w1={self.w1:.4f}, w2={self.w2:.4f}, bias={self.bias:.4f}")

        for _ in range(epochs):
            for j in range(len(inputs)):
                weighted_sum = self.w1 * inputs[j][0] + self.w2 * inputs[j][1] + self.bias
                prediction = self._step_function(weighted_sum)
                error = outputs[j][0] - prediction
                
                # Atualização dos pesos e bias
                self.w1 += learning_rate * error * inputs[j][0]
                self.w2 += learning_rate * error * inputs[j][1]
                self.bias += learning_rate * error
        
        print("Treinamento concluído!")
        print(f"Pesos finais: w1={self.w1:.4f}, w2={self.w2:.4f}, bias={self.bias:.4f}\n")

    def predict(self, x1, x2):
        weighted_sum = (x1 * self.w1) + (x2 * self.w2) + self.bias
        prediction = self._step_function(weighted_sum)
        return prediction

if __name__ == '__main__':
    # Entradas padrão para portas lógicas de 2 entradas
    inputs = [[0,0], [0,1], [1,0], [1,1]]
    
    # Saídas correspondentes à porta lógica OR
    outputs = [[0], [1], [1], [1]]

    perceptron_or = Perceptron()
    perceptron_or.train(inputs=inputs, outputs=outputs)

    # Testando o Perceptron treinado
    print("Testando o Perceptron treinado para a porta OR:")
    print(f"0 OR 0 -> {perceptron_or.predict(0, 0)}")
    print(f"0 OR 1 -> {perceptron_or.predict(0, 1)}")
    print(f"1 OR 0 -> {perceptron_or.predict(1, 0)}")
    print(f"1 OR 1 -> {perceptron_or.predict(1, 1)}")