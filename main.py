import os
import urllib.request
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import copy

# ==========================================
# 1. DOWNLOAD AUTOMÁTICO DO DATASET
# ==========================================
def download_data():
    url_train = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
    url_test = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
    
    if not os.path.exists('KDDTrain+.txt'):
        print("Baixando KDDTrain+.txt...")
        urllib.request.urlretrieve(url_train, 'KDDTrain+.txt')
    if not os.path.exists('KDDTest+.txt'):
        print("Baixando KDDTest+.txt...")
        urllib.request.urlretrieve(url_test, 'KDDTest+.txt')
    print("Arquivos de dados prontos!")

# ==========================================
# 2. PREPARAÇÃO DOS DADOS
# ==========================================
def load_and_preprocess_data():
    col_names = [
        "duration", "protocol_type", "service", "flag", "src_bytes",
        "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
        "num_failed_logins", "logged_in", "num_compromised", "root_shell",
        "su_attempted", "num_root", "num_file_creations", "num_shells",
        "num_access_files", "num_outbound_cmds", "is_host_login",
        "is_guest_login", "count", "srv_count", "serror_rate",
        "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
        "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
        "dst_host_srv_count", "dst_host_same_srv_rate",
        "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
        "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
        "dst_host_srv_serror_rate", "dst_host_rerror_rate",
        "dst_host_srv_rerror_rate", "attack_type", "difficulty_level"
    ]

    df_train = pd.read_csv('KDDTrain+.txt', names=col_names, header=None)
    df_test = pd.read_csv('KDDTest+.txt', names=col_names, header=None)

    df_train.drop('difficulty_level', axis=1, inplace=True)
    df_test.drop('difficulty_level', axis=1, inplace=True)

    y_train_full = (df_train['attack_type'] != 'normal').astype(np.float32)
    y_test = (df_test['attack_type'] != 'normal').astype(np.float32)

    X_train_full = df_train.drop('attack_type', axis=1)
    X_test = df_test.drop('attack_type', axis=1)

    cat_cols = ['protocol_type', 'service', 'flag']
    num_cols = [col for col in X_train_full.columns if col not in cat_cols]

    X_train_full_enc = pd.get_dummies(X_train_full, columns=cat_cols)
    X_test_enc = pd.get_dummies(X_test, columns=cat_cols)
    X_test_enc = X_test_enc.reindex(columns=X_train_full_enc.columns, fill_value=0)

    scaler = StandardScaler()
    X_train_full_enc[num_cols] = scaler.fit_transform(X_train_full_enc[num_cols])
    X_test_enc[num_cols] = scaler.transform(X_test_enc[num_cols])

    X_train_full_enc = X_train_full_enc.astype(np.float32)
    X_test_enc = X_test_enc.astype(np.float32)
    
    return X_train_full_enc, y_train_full, X_test_enc, y_test

# ==========================================
# 3. DEFINIÇÃO DA REDE NEURAL MLP
# ==========================================
class IntrusionDetectionMLP(nn.Module):
    def __init__(self, input_size):
        super(IntrusionDetectionMLP, self).__init__()
        self.layer1 = nn.Linear(input_size, 128)
        self.relu1 = nn.ReLU()
        self.layer2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.output_layer = nn.Linear(64, 1)

    def forward(self, x):
        x = self.relu1(self.layer1(x))
        x = self.relu2(self.layer2(x))
        x = self.output_layer(x)
        return x

# ==========================================
# 4. EXECUÇÃO PRINCIPAL
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo de processamento: {device}\n")

    download_data()
    X_train_full_enc, y_train_full, X_test_enc, y_test = load_and_preprocess_data()

    # Divisão 80/20
    split_idx = int(len(X_train_full_enc) * 0.8)
    X_train, y_train = X_train_full_enc.iloc[:split_idx].values, y_train_full.iloc[:split_idx].values
    X_val, y_val = X_train_full_enc.iloc[split_idx:].values, y_train_full.iloc[split_idx:].values

    # Tensores
    X_train_t = torch.tensor(X_train).to(device)
    y_train_t = torch.tensor(y_train).view(-1, 1).to(device)
    X_val_t = torch.tensor(X_val).to(device)
    y_val_t = torch.tensor(y_val).view(-1, 1).to(device)
    X_test_t = torch.tensor(X_test_enc.values).to(device)
    y_test_t = torch.tensor(y_test.values).view(-1, 1).to(device)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    input_size = X_train.shape[1]
    model = IntrusionDetectionMLP(input_size).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 50
    patience = 5
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_weights = None
    train_losses, val_losses = [], []

    print("\nIniciando Treinamento...")
    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * batch_X.size(0)
            
        epoch_train_loss /= len(train_dataset)
        train_losses.append(epoch_train_loss)
        
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss = criterion(val_outputs, y_val_t).item()
            val_losses.append(val_loss)
        
        print(f"Época {epoch+1:02d}/{epochs} | Loss Treino: {epoch_train_loss:.4f} | Loss Val: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_weights = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early Stopping acionado na época {epoch+1}!")
                break

    model.load_state_dict(best_model_weights)

    # Plot das curvas
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Loss de Treino')
    plt.plot(val_losses, label='Loss de Validação')
    plt.title('Curvas de Aprendizado')
    plt.xlabel('Épocas')
    plt.ylabel('BCEWithLogitsLoss')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Avaliação
    print("\nAvaliando modelo no conjunto de testes...")
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_t)
        test_probs = torch.sigmoid(test_logits)
        y_pred = (test_probs >= 0.5).float().cpu().numpy()

    y_test_np = y_test_t.cpu().numpy()

    print("\n--- RESULTADOS FINAIS ---")
    print(f"Acurácia: {accuracy_score(y_test_np, y_pred):.4f}")
    print(f"Precisão: {precision_score(y_test_np, y_pred):.4f}")
    print(f"Recall:   {recall_score(y_test_np, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test_np, y_pred):.4f}")

    # Matriz de Confusão
    cm = confusion_matrix(y_test_np, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal (0)', 'Ataque (1)'], 
                yticklabels=['Normal (0)', 'Ataque (1)'])
    plt.title('Matriz de Confusão (Limiar = 0.5)')
    plt.ylabel('Rótulo Verdadeiro')
    plt.xlabel('Rótulo Predito')
    plt.show()