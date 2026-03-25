# GPT from Scratch

Character-level language model implementation trained on Shakespeare text.

## Setup

### Requirements
- Python 3.8+
- PyTorch
- matplotlib

### Install Dependencies
```bash
pip install torch matplotlib
```

### Download Dataset
```bash
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -O shakespeare.txt
```

## Project Structure

**Part 1: Data Preparation**
- Character-level tokenization
- Sliding window dataset creation

**Part 2: GPT Architecture**
- Multi-head attention
- Transformer decoder blocks
- Positional encoding

**Part 3: Training**
- Loss computation
- Model optimization

**Part 4: Sampling**
- Top-k sampling
- Greedy decoding
- Temperature-based sampling

## Run

```bash
python main.py
```

## Sampling Methods

| Method | Description |
|--------|-------------|
| **Greedy Decoding** | Selects highest probability token |
| **Top-k Sampling** | Samples from top k most likely tokens |
| **Temperature Sampling** | Adjusts probability distribution randomness |
