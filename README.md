# 💊 Pharmacy GPT-2 Chatbot

This project is a **domain-fine-tuned GPT-2 language model** designed as a virtual pharmacist.\
It answers customer questions about medicines, supplements, and basic health topics.

What started as experimenting with GPT-2 fine-tuning evolved into a **fully interactive chatbot** that generates pharmacist-style responses.

> ⚠️ **Disclaimer:** This project is for **educational purposes only** and is **not a substitute for professional medical advice**.

---

## 🚀 Features

- ✅ Fine-tuned **GPT-2** on a custom pharmacy Q&A dataset
- ✅ Structured dialogue: `Customer:` → `Pharmacist:`
- ✅ End-to-end training pipeline (data loading → training → inference)
- ✅ Interactive CLI chatbot for real-time Q&A
- ✅ GPU-supported training (tested on **NVIDIA GTX 980 Ti**)
- ✅ Lightweight repository (model weights excluded)

---

## 🧠 How It Works

The model observes:

- Customer question text

Actions:

- Generate pharmacist-style answers

Rewards (conceptual):

- Accurate, helpful answers
- Avoid generating unrelated or unsafe responses

**Training setup:**

- **Model:** GPT-2 (causal language model)
- **Framework:** PyTorch + Hugging Face Transformers
- **Input:** Customer questions
- **Output:** Pharmacist-style answers

### Dataset Format

JSONL structure:

```json
{"prompt": "Customer: What medicine can I take for a headache?", "completion": " Pharmacist: Acetaminophen may help relieve mild headaches."}
```

---

## 📦 Installation

```bash
git clone https://github.com/Sc-Luka/Pharmacy-GPT2-Chatbot.git
cd Pharmacy-GPT2-Chatbot
```

Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python train.py
```

Fine-tunes GPT-2 on your pharmacy dataset.

---

## 🎮 Chat with the Model

```bash
python inference.py
```

Interact in real-time:

```
Customer: Can I take vitamin C with aspirin?
Pharmacist: It's generally safe to take vitamin C with aspirin, but always follow your doctor's instructions.
```

---

## 🛠 Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- NumPy

---

## 📌 Future Improvements

- Add more diverse health topics
- Experiment with **LoRA** or **PEFT** for lightweight fine-tuning
- Deploy as a web-based chatbot
- Integrate context memory for multi-turn conversations

---

## 🔥 Inspiration

From a basic GPT-2 model to a fully interactive domain-specific chatbot for pharmacy Q&A.

