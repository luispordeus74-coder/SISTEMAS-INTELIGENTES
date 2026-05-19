# Detecção de Intrusão em Redes com MLP (PyTorch)

Este repositório contém a implementação do 5º Projeto da disciplina de Sistemas Inteligentes (PAM0466) da UFERSA. O objetivo é construir um Sistema de Detecção de Intrusão (IDS) utilizando um Perceptron Multicamadas (MLP) para classificar conexões de rede como normais ou ataques.

## Conjunto de Dados
O projeto utiliza o dataset **NSL-KDD**. O script foi configurado para baixar automaticamente os arquivos `KDDTrain+.txt` e `KDDTest+.txt` caso não estejam presentes no diretório local.

## Arquitetura e Detalhes
* **Framework:** PyTorch
* **Modelo:** Multilayer Perceptron (MLP) com duas camadas ocultas (128 e 64 neurônios).
* **Função de Perda:** `BCEWithLogitsLoss`
* **Otimizador:** Adam
* **Prevenção de Overfitting:** Early Stopping (paciência = 5) e divisão sequencial de 20% para validação.

## Como executar

1. Clone este repositório:
   ```bash
   git clone [https://github.com/luispordeus74-coder/SISTEMAS-INTELIGENTES.git](https://github.com/luispordeus74-coder/SISTEMAS-INTELIGENTES.git)
   cd SEU_REPOSITORIO
