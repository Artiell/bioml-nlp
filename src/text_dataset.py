from torch.utils.data import Dataset, DataLoader
import torch
from torch import Tensor


class TextDataset(Dataset):
    """
    Dataset PyTorch pour l'encodage one-hot de phrases.

    Args:
        sentences (list[str]): Liste des phrases
        labels (list[int]): Labels encodés (0 à num_classes-1)
        vocab (dict): Dictionnaire mot -> id
        max_length (int): Longueur maximale des phrases (padding/troncature)

    Returns:
        tuple: (sentence_tensor, label_tensor)
            - sentence_tensor: (max_length, vocab_size) one-hot
            - label_tensor: (1,) classe encodée
    """

    def __init__(self, sentences, labels, vocab, max_length):
        self.sentences = sentences
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        label = self.labels[idx]
        encoded_sentence = self.encode_sentences(
            [sentence], self.vocab, self.max_length)[0]

        sentence_tensor = encoded_sentence.float()
        label_tensor = torch.tensor(label, dtype=torch.long)

        return sentence_tensor, label_tensor

    def encode_sentences(self, sentences, vocab, max_length) -> Tensor:
        """Encode une liste de phrases en vecteurs one-hot."""
        encoded_sentences = []
        for sentence in sentences:
            ids = []
            for word in sentence.split():
                if word in vocab:
                    ids.append(vocab[word])
                else:
                    ids.append(vocab['<UNK>'])

            # Pad or truncate the sequence
            if len(ids) < max_length:
                ids.extend([vocab['<PAD>']] * (max_length - len(ids)))
            else:
                ids = ids[:max_length]

            # One-hot encode the sequence of IDs
            one_hot = torch.zeros((max_length, len(vocab)))
            for i, idx in enumerate(ids):
                one_hot[i][idx] = 1

            encoded_sentences.append(one_hot)

        return torch.stack(encoded_sentences)
