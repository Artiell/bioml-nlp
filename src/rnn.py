import torch
import torch.nn as nn


class RNN(nn.Module):
    """
    Réseau de neurones récurrents (RNN) pour la classification de sentiments.

    Architecture:
        - Couche d'embedding : input_size -> emb_size
        - Couche récurrente  : (emb_size + hidden_size) -> hidden_size
        - Couche de sortie   : (emb_size + hidden_size) -> output_size

    Args:
        input_size (int): Taille du vocabulaire
        hidden_size (int): Dimension du hidden state
        output_size (int): Nombre de classes de sortie
        emb_size (int): Dimension des embeddings
    """

    def __init__(self, input_size, hidden_size, output_size, emb_size):
        super(RNN, self).__init__()
        self.hidden_size = hidden_size
        self.i2e = nn.Linear(input_size, emb_size)
        self.i2h = nn.Linear(emb_size + hidden_size, hidden_size)
        self.i2o = nn.Linear(emb_size + hidden_size, output_size)
        self.tanh = nn.Tanh()

    def forward(self, input, hidden):
        embed = self.i2e(input)
        combined = torch.cat((embed, hidden), 1)
        hidden = self.tanh(self.i2h(combined))
        new_combined = torch.cat((embed, hidden), 1)
        output = self.i2o(new_combined)
        # output = torch.softmax(output, dim=1)
        return output, hidden

    def init_hidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        return torch.zeros(batch_size, self.hidden_size, device=device)

    def train_once(self, train_loader, optimizer, device, class_weights=None):
        criterion = nn.CrossEntropyLoss(
            weight=class_weights) if class_weights is not None else nn.CrossEntropyLoss()

        self.train()
        total = 0
        correct = 0
        epoch_loss = 0

        for words, sentiments in train_loader:
            words = words.to(device)
            sentiments = sentiments.to(device)
            optimizer.zero_grad()
            hidden = self.init_hidden(words.size(1), device=device)

            for w in words:
                output, hidden = self(w, hidden)

            loss = criterion(output, sentiments)
            epoch_loss += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=5.0)
            optimizer.step()

            _, predicted = torch.max(output, 1)
            correct += (predicted == sentiments).sum().item()
            total += sentiments.size(0)

        epoch_train_loss = epoch_loss / len(train_loader)
        epoch_train_accuracy = correct / len(train_loader.dataset)
        return epoch_train_loss, epoch_train_accuracy

    def train_model(self, train_loader, val_loader, optimizer, num_epochs, device, class_weights=None, scheduler=None, patience=5):
        train_loss_history = []
        train_accuracy_history = []
        val_loss_history = []
        val_accuracy_history = []

        best_val_accuracy = 0.0
        best_epoch = 0
        patience_counter = 0

        for epoch in range(num_epochs):
            epoch_train_loss, epoch_train_accuracy = self.train_once(
                train_loader, optimizer, device, class_weights
            )

            val_accuracy, val_loss = self.test_model(val_loader, device)

            train_loss_history.append(epoch_train_loss)
            train_accuracy_history.append(epoch_train_accuracy)
            val_loss_history.append(val_loss)
            val_accuracy_history.append(val_accuracy)

            if scheduler is not None:
                scheduler.step(val_loss)

            # Early stopping
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                best_epoch = epoch
                patience_counter = 0
                torch.save(self.state_dict(), "rnn_best_model.pth")
                marker = "/!\\"
            else:
                patience_counter += 1
                marker = ""

            print(
                f"{marker} Epoch {epoch+1}/{num_epochs} | "
                f"Train Accuracy: {epoch_train_accuracy:.4f}, Train Loss : {epoch_train_loss:.4f} || "
                f" Val Accuracy: {val_accuracy:.4f}, Val Loss: {val_loss:.4f}"
            )

            if patience_counter >= patience:
                print(f"\nEarly stopping à l'epoch {epoch+1}")
                print(
                    f"Meilleure val accuracy: {best_val_accuracy:.4f} (epoch {best_epoch+1})")
                self.load_state_dict(torch.load("rnn_best_model.pth"))
                break

        return train_loss_history, val_loss_history, train_accuracy_history, val_accuracy_history

    def test_model(self, test_loader, device):
        self.eval()
        criterion = nn.CrossEntropyLoss()
        correct = 0
        epoch_loss = 0

        with torch.no_grad():
            for words, sentiments in test_loader:
                words = words.to(device)
                sentiments = sentiments.to(device)
                hidden = self.init_hidden(words.size(1), device=device)

                for w in words:
                    output, hidden = self(w, hidden)

                loss = criterion(output, sentiments)
                epoch_loss += loss.item()

                _, predicted = torch.max(output, 1)
                correct += (predicted == sentiments).sum().item()

            epoch_test_loss = epoch_loss / len(test_loader)
            epoch_test_accuracy = correct / len(test_loader.dataset)
        return epoch_test_accuracy, epoch_test_loss
