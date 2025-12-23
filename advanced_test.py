import torch
import torch.nn as nn
import torch.optim as optim

class AdvancedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(10, 5)
        self.decoder = nn.Linear(5, 10)

    def forward(self, x):
        return self.decoder(torch.relu(self.encoder(x)))

def train_loop(model, dataloader):
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    criterion = nn.CrossEntropyLoss()
    
    for batch_idx, (data, target) in enumerate(dataloader):
        optimizer.zero_grad()
        
        logits = model(data)
        
        probs = torch.nn.functional.softmax(logits, dim=1) 
        
        loss = criterion(probs, target)
        loss.backward()
        optimizer.step()

def validation_step(model, val_data, val_targets):
    output = model(val_data)
    return output

def calculate_custom_loss(predictions, targets):
    # --- LEVEL 6 DIFFICULTY: Silent Broadcasting Failure ---
    
    diff = predictions - targets  
    
    return torch.mean(diff ** 2)