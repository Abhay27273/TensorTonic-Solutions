class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        tokens = []
        for text in texts:
            tokens.extend(text.lower().split())
            
        unique_words = sorted(set(tokens))
        
        token_id = 4
        self.word_to_id = {self.pad_token: 0, self.unk_token:1, self.bos_token:2, self.eos_token: 3}
        
        self.id_to_word = {0:self.pad_token, 1:self.unk_token, 2:self.bos_token, 3:self.eos_token}
        
        for word in unique_words:
            self.word_to_id[word] = token_id
            self.id_to_word[token_id] = word
            token_id+=1
        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        tokens = text.lower().split()
        token_ids = []

        for token in tokens:
            token_ids.append(self.word_to_id.get(token,1))
        return token_ids
            

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        decoded = []

        for id in ids:
            decoded.append(self.id_to_word.get(id, self.unk_token))
        return " ".join(decoded)