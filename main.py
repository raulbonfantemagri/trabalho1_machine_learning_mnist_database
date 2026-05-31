# Arquitetura Básica de Redes Neurais
# Professor: Giancarlo Dondoni Salton
# Estudante: Raul Bonfante Magri - 2211100025
# UFFS - Chapecó - SC - 31/15/2026

# Tempo médio de Execução: ~3 min
# Accuracy médio: 96.5%
# Total de 411 linhas de código

# Parametros Globais
_LEARNING_RATE = 0.01 #Learging rate da rede neural (alfa)
_BATCH_SIZE = 32 #Tamanho dos lotes (batchs) para o treino (60000/32 = 1875)
_MAX_EPOCH = 200 #Quantidade maxima de epocás que o código vai rodar o treinamento (Parametro de Parada)

# README
# Para a execução do código, precisa ter uma pasta chamado, "input"
# Nesse arquivo precisa de todos os arquivos de dados com os mesmos nomes que tinham ao baixar a database:
# train-images-idx3-ubyte/train-images-idx3-ubyte
# train-labels-idx1-ubyte/train-labels-idx1-ubyte
# t10k-images-idx3-ubyte/t10k-images-idx3-ubyte
# t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte

# Importe das bibliotécas necessárias
import matplotlib.pyplot as plt
import struct
from array import array
from os.path  import join
import numpy as np # linear algebra
import time

# [Código para extração dos dados]

# O seguinte código e a database usada vieram dos seguintes links
# https://www.kaggle.com/code/hojjatk/read-mnist-dataset/notebook
# https://www.kaggle.com/datasets/hojjatk/mnist-dataset

#
# This is a sample Notebook to demonstrate how to read "MNIST Dataset"
#

#
# MNIST Data Loader Class
#
class MnistDataloader(object):
    def __init__(self, training_images_filepath,training_labels_filepath,
                 test_images_filepath, test_labels_filepath):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath
    
    def read_images_labels(self, images_filepath, labels_filepath):        
        labels = []
        with open(labels_filepath, 'rb') as file:
            magic, size = struct.unpack(">II", file.read(8))
            if magic != 2049:
                raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
            labels = array("B", file.read())        
        
        with open(images_filepath, 'rb') as file:
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            if magic != 2051:
                raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
            image_data = array("B", file.read())        
        images = []
#As modificações abaixo foram feitas para que a saida seja uma lista de arrays, invés de uma lista de matrizes
#        for i in range(size):
#            images.append([0] * rows * cols)
        for i in range(size):
            img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
#            img = img.reshape(28, 28)
#            images[i][:] = img
            img = (img/255).astype(np.float32) #normaliza os dados (0,1) pra facilitar o treino, muda a tipagem para acelerar o treino
            images.append(img)
        
        return images, labels
            
    def load_data(self):
        x_train, y_train = self.read_images_labels(self.training_images_filepath, self.training_labels_filepath)
        x_test, y_test = self.read_images_labels(self.test_images_filepath, self.test_labels_filepath)
        return (x_train, y_train),(x_test, y_test) 

# [Código da rede neural]

# Essa função serve para criar a rede neural com pesos/bias aleatórios
#   In >> archtecture[qtd_neuronios*num_camadas] = archtecture[5,7,7,2]
#   Out << network (com 'weights' e 'bias' aleatórios)
def create_network(arch):
    net = [] #Rede

    #Para cada camada da rede neural
    for layer_id in range(1, len(arch)):
        
        num_inputs = arch[layer_id-1] #Numero de entradas/pesos por neuronio na camada
        num_neurons = arch[layer_id] #Numero de neuronios na camada

        #Cria os pesos e bias de forma semi aleatória
            #Numero aleatório entre (-inf, +inf), com curva normal centrada em 0, multiplicado por raiz quadrada de 1/tamanho da camada anterior
            #Aparentimente, declarar dessa forma é mais eficiente e não estoda o softmax
        weights = (np.random.randn(num_neurons, num_inputs) * np.sqrt(1 / num_inputs)).astype(np.float32)
        bias = np.zeros(num_neurons, dtype=np.float32) #Bias zerado pq a IA disse que era uma boa

        layer = {
            "W": weights,
            "b": bias
        }
        
        net.append(layer)
    
    return net

# Essa função executa uma rede neural com uma entrada e funções desejadas
#   In >> network[layer][neuron]{[weight],bias}, (a rede neural)
#         activation_function, (para as camadas internas)
#         output_activation_function, (para a camada de saida)
#         input[batch_size][len(network[0])] (entrada da rede)
#   Out << output[len(network[-1])], (saida da rede)
#          z_values, (os valores de z por camada)
#          activations (os valores de a por camada)
def foward_pass(network, activation_function, output_activation_function, inputs):

    all_z_values = []
    all_layer_activations = [inputs]
    previous_layer = inputs

    for i, layer in enumerate(network):
        
        #Extrai a matriz de pesos e o vetor de bias da camada
        W = layer["W"]
        b = layer["b"]

        #Calcula a saida de todos os neuronios de uma vez
        z_values = np.dot(previous_layer, W.T) + b

        #Se for a ultima camada usa a função de ativação pra saida
        if i == len(network)-1:
            activation_function = output_activation_function

        #Aplica a função de ativação nos valores calculados de z
        layer_activation = activation_function(z_values)

        #Guarda os valores que seram necessários para o backpropagation
        all_z_values.append(z_values)
        all_layer_activations.append(layer_activation)
        
        #Proxima camada vai usar a saida da atual como entrada
        previous_layer = layer_activation

    #Retorna o resultado da rede neural, os z's calculados os a's depois da ativação
    return {
        "output": previous_layer,
        "z_values": all_z_values,
        "activations": all_layer_activations
    }

# Essa função usa o erro, os Z's, e as ativações calculadas para percorrer uma 
# rede neural de trás para frente modificando os pesos e bias quando necessário
#   In >> network[layer][neuron]{[weight],bias}, (a rede neural)
#         prediction, (a previsão da rede neural sobre a entrada em questão)
#         expected, (a resposta correta esperada codificada usando one hot encoding)
#         activation_function_derivative, (a função de ativação derivada)
#         activations, (array das ativações calculadas por camada)
#         batch_size, (tamanho do lote dos dados que estão sendo treinados)
#         learning_rate (aquele alfa que controla a velocidade de aprendizado)
#   Out << network[layer][neuron]{[weight],bias} (a rede com pesos e bias atualizados)
def backpropagation(network, prediction, expected, activation_function_derivative, z_values, activations, batch_size = 1, learning_rate = 0.01):
    
    #Cria o vetor de sigma
    network_size = len(network)
    sigma_values = [None]*network_size

    #Calculo do sigma para a camada de saida
    sigma_values[-1] = prediction - expected

    #Calculo do sigma para as camadas escondidas
    for layer_id in range(network_size - 2, -1, -1):
        #Extrai os pesos da camada acima
        W_next = network[layer_id + 1]["W"]
        #Calcula o sigma da camada atual
        sigma_values[layer_id] = (np.dot(sigma_values[layer_id + 1], W_next) * activation_function_derivative(activations[layer_id + 1]))

    #Atualiza os pesos e bias
    for layer_id, layer in enumerate(network):

        #Entrada da camada
        previous_act = activations[layer_id]

        #Calcula a correção necessária para os neuronios da camada
        correction_W = (sigma_values[layer_id].T @ previous_act) / batch_size
        correction_b = np.mean(sigma_values[layer_id], axis=0)

        #Atualiza pesos
        network[layer_id]["W"] -= (learning_rate * correction_W)

        #Atualiza bias
        network[layer_id]["b"] -= (learning_rate * correction_b)

    return network

# [Código Principal]

# Inicia medição de tempo
start_time = time.perf_counter()

# Carrega os dados usando o código providenciado junto ao dataset
training_images_filepath = 'input/train-images-idx3-ubyte/train-images-idx3-ubyte'
training_labels_filepath = 'input/train-labels-idx1-ubyte/train-labels-idx1-ubyte'
test_images_filepath = 'input/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte'
test_labels_filepath = 'input/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte'

mnist_dataloader = MnistDataloader(
    training_images_filepath,
    training_labels_filepath,
    test_images_filepath,
    test_labels_filepath
)

(x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()

# Cria a rede inicial com valores aleatórios nos pesos/bias
neurons_per_layer = [784, 32, 16, 10] #784 pixels da imagem como entrada, 2 camadas escondidas, 10 numeros possiveis como saida
network = create_network(neurons_per_layer)

# Funções de ativação que vão ser usadas
def sigmoid(x): # 1 / (1 + e^(-x))
    for i in range(len(x)):
        x[i] = 1 / (1 + np.exp(-x[i]))
    return x

def sigmoid_derivative(x): # x * (1-x)
    return x*(1-x)

def softmax(x): # e^(xi) / Sum^k_(j=1) (e^xj)
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x,axis=1,keepdims=True)

# Função de one hot encoding que vai ser necessária para transcrever a saida esperada
def one_hot_encoding(label, size=10):
    y = np.zeros(size)
    y[label] = 1
    return y

# Função de calculo do Loss (Cross Entropy)
def cross_entropy(prediction,expected):
    epsilon = 1e-15
    prediction = np.clip(prediction, epsilon, 1 - epsilon)
    loss = -np.sum(expected * np.log(prediction))
    return loss / prediction.shape[0]

# Parametros de treinamento
learning_rate = _LEARNING_RATE #Learging rate da rede neural
batch_size = _BATCH_SIZE #Tamanho dos lotes (batchs) para o treino

# Parametros de parada do código
max_epoch = _MAX_EPOCH #Quantidade maxima de epocás que o código vai rodar o treinamento
epoch = 0

# Treino
loss_per_epoch = []
while epoch < max_epoch:
    loss_sum = 0
    bath_count = 0
    #Cada epocá executa o foward_pass e backpropagation para todo o dataset de treino
    for i in range(int(len(x_train) // batch_size)): #Garante divisão inteira
        print(f"Epoch{epoch+1}: ", end='')
        print((i+1)*batch_size, end='\n')

        #Cria o batch atual
        start = i*batch_size
        end = start + batch_size
        x_batch = x_train[start:end]
        y_batch = y_train[start:end]

        #Foward Pass
        result = foward_pass(network, sigmoid, softmax, x_batch)

        #One Hot Encoding da saida esperada
        expected = np.array([one_hot_encoding(label) for label in y_batch],dtype=np.float32)

        #Calcula o loss
        loss_sum += cross_entropy(result["output"], expected)
        bath_count += 1

        #Backpropagation
        network = backpropagation(network, np.array(result["output"]), np.array(expected), sigmoid_derivative, result["z_values"], result["activations"], batch_size, learning_rate)

    #Salva o Loss, vai pra próxima epoch
    loss_per_epoch.append(loss_sum/bath_count)
    epoch += 1

# Termina medição de tempo
end_time = time.perf_counter()
print(f"\nTempo de treino: {end_time - start_time:.3f} segundos")

# Cria as variaveis necessárias para avaliação da rede:
#   matriz de confusão: True Positive, False Positive, True Negative e False Negative
#   numero de acertos, numero de testes
confusion_matrix = np.zeros((10, 10), dtype=int)
stats = []
for _ in range(10):
    stats.append({"TP": 0,"FP": 0,"TN": 0,"FN": 0})
correct = 0
total = 0

# Usa a rede neural treinada na database de teste (10000 casos)
#print(f"Testando {len(x_test)} casos")
for i in range(len(x_test)):

    #Testa a rede usando o mesmo código de foward_pass
    result = foward_pass(network, sigmoid, softmax, np.array([x_test[i]]))

    #Extrai o resultado
    predicted = np.argmax(result["output"][0])
    actual = y_test[i]

    #Matriz de confusão
    confusion_matrix[actual][predicted] += 1

    #Verifica se o resultado é correto
    total += 1
    if predicted == actual:
        correct += 1

    #Passa por cada saida possivel, verifica o resultado, atualiza estatisticas
    for digit in range(10):

        predicted_positive = (predicted == digit)
        actual_positive = (actual == digit)

        if predicted_positive and actual_positive:
            stats[digit]["TP"] += 1
        elif predicted_positive and not actual_positive:
            stats[digit]["FP"] += 1
        elif not predicted_positive and actual_positive:
            stats[digit]["FN"] += 1
        else:
            stats[digit]["TN"] += 1

print("\n------------------------------------------------------------\n")
# Métricas Globais
TP = sum(s["TP"] for s in stats)
FP = sum(s["FP"] for s in stats)
FN = sum(s["FN"] for s in stats)
TN = sum(s["TN"] for s in stats)

accuracy = correct / total
precision = TP / (TP + FP)
recall = TP / (TP + FN)
f1_score = (2 * precision * recall / (precision + recall))

print(f"Accuracy : {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall   : {recall:.6f}")
print(f"F1 Score : {f1_score:.6f}")
# Precision, Recall e F1 Score apresentaram o mesmo valor da accuracy global 
# Isso ocorre porque o problema possui apenas uma classe correta por imagem e a avaliação foi realizada utilizando micro-average

# Métricas por classe
precision_per_class = []
recall_per_class = []
f1_score_per_class = []
for digit in range(10):
    prec = stats[digit]["TP"] / ( stats[digit]["TP"] + stats[digit]["FP"])
    precision_per_class.append(prec)

    recall = stats[digit]["TP"] / ( stats[digit]["TP"] + stats[digit]["FN"])
    recall_per_class.append(recall)

    f1 = 2*prec*recall / (prec + recall)
    f1_score_per_class.append(f1)

#plt.bar(range(10),precision_per_class)
#plt.xlabel("Classe")
#plt.ylabel("Precision")
#plt.title("Precision por classe")
#plt.show()

#plt.bar(range(10),recall_per_class)
#plt.xlabel("Classe")
#plt.ylabel("Recall")
#plt.title("Recall por classe")
#plt.show()

plt.bar(range(10),f1_score_per_class)
plt.xlabel("Classe")
plt.ylabel("F1 Score")
plt.title("F1 Score por classe")
plt.show()

# Matriz de Confusão
plt.imshow(confusion_matrix)
plt.title("Matriz de Confusão (Inteira)")
plt.show()

# Loss por Epoch
plt.plot(loss_per_epoch)
plt.title("Loss por Época")
plt.xlabel("Época")
plt.ylabel("Loss (Cross Entropy)")
plt.show()

print("\n------------------------------------------------------------\n")

# Analise dos resultados
#
# A rede neural obtem uma accuracy alta no conjunto de teste, em média 96.5% com um tempo de execução relativamente baixo ~3 min.
# Na maioria das execuções as classes 0 e 1 mostraram os melhores resultados, enquanto a classe 9 os piores.
# O F1-Score por classe, a Matriz de Confusão e o Loss por Época demonstram que a rede neural aprendeu a diferenciar os digitos com sucesso.
# Os resultados demonstram que a implementação do algoritmo de foward_pass e backpropagation funcionaram como esperado,
#   sendo capaz de ajustar os pesos da rede e produzir um resultado com desempenho elevado para esse problema de classificação
