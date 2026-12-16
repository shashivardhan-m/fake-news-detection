"""Optional pretrained classifier; no downloads on import. Pinned model revision."""
import numpy as np


class PretrainedClassifier:
    def __init__(self, revision, epochs=2, seed=42, batch_size=8, max_length=256):
        self.revision, self.epochs, self.seed = revision, epochs, seed
        self.batch_size, self.max_length = batch_size, max_length

    def fit(self, texts, labels):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        repo = "distilbert/distilbert-base-uncased"
        self.tokenizer = AutoTokenizer.from_pretrained(repo,revision=self.revision,trust_remote_code=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            repo,revision=self.revision,num_labels=2,trust_remote_code=False,use_safetensors=True).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(),lr=2e-5)
        rng = np.random.default_rng(self.seed)
        self.model.train()
        for epoch in range(self.epochs):
            order = rng.permutation(len(texts))
            for start in range(0,len(order),self.batch_size):
                idx = order[start:start+self.batch_size]
                encoded = self.tokenizer([texts[i] for i in idx],padding=True,truncation=True,
                                         max_length=self.max_length,return_tensors="pt").to(self.device)
                y = torch.tensor(np.asarray(labels)[idx],dtype=torch.long,device=self.device)
                optimizer.zero_grad(set_to_none=True)
                loss = self.model(**encoded,labels=y).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                optimizer.step()
            print(f"DistilBERT epoch {epoch+1}/{self.epochs}",flush=True)
        return self

    def predict_proba(self,texts):
        import torch
        self.model.eval()
        batches=[]
        with torch.inference_mode():
            for start in range(0,len(texts),self.batch_size):
                encoded=self.tokenizer(list(texts[start:start+self.batch_size]),padding=True,truncation=True,
                                       max_length=self.max_length,return_tensors="pt").to(self.device)
                batches.append(torch.softmax(self.model(**encoded).logits,dim=1).cpu().numpy())
        return np.concatenate(batches) if batches else np.empty((0,2))
