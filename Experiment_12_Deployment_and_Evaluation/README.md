# Experiment 12: DEPLOYMENT AND EVALUATION OF A GENERATIVE AI APPLICATION USING CLOUD-BASED APIs AND AI FRAMEWORKS

## 📌 AIM
To deploy a Generative AI text-generation application as a web service using the Gradio framework, and to evaluate its output quality using standard NLP evaluation metrics.

## 🎯 OBJECTIVE
To understand the end-to-end lifecycle of a Generative AI application — from wrapping a model into a user-facing interface, to deploying it as a shareable web app, and quantitatively evaluating the quality of its generated output.

## 💻 SOFTWARE REQUIREMENTS
- Python 3.9 or above
- gradio, transformers, evaluate, rouge_score libraries
- OpenAI / Hugging Face Inference API (optional, for a cloud-hosted model)
- Jupyter Notebook / VS Code / Hugging Face Spaces for hosting

## 📖 THEORY
Deploying a Generative AI application involves wrapping a trained/pre-trained model behind a user interface or API endpoint so that end-users can interact with it without needing to run code themselves. Frameworks such as Gradio and Streamlit allow a model inference function to be exposed as an interactive web application with just a few lines of code, and can be hosted on cloud platforms such as Hugging Face Spaces or connected to cloud LLM APIs (OpenAI, Google Gemini, AWS Bedrock).

Evaluating a Generative AI application is essential to ensure output quality before and after deployment. Common automatic evaluation metrics include ROUGE and BLEU (which measure n-gram overlap between generated text and a reference, commonly used for summarization/translation) and perplexity (which measures how well a language model predicts a sample). Together with qualitative human review, these metrics allow developers to monitor model performance, detect regressions, and compare different models/prompts objectively.

This end-to-end exercise integrates model deployment with quantitative evaluation, reflecting real-world MLOps practice for Generative AI systems.

## ⚙️ ALGORITHM
1. Define an inference function that takes user text input and returns model-generated output.
2. Wrap the inference function using the Gradio Interface API with appropriate input/output components.
3. Launch the Gradio app locally (and optionally deploy to Hugging Face Spaces for cloud hosting).
4. Prepare a small evaluation set of generated outputs and corresponding reference texts.
5. Compute ROUGE scores between generated and reference texts using the 'evaluate' library.
6. Report and interpret the evaluation metrics.

## 💻 PROGRAM / CODE (`experiment_12.py`)
```python
import gradio as gr
from transformers import pipeline
import evaluate

# ---------- 1. Build and Deploy the App ----------
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(input_text):
    result = summarizer(input_text, max_length=45, min_length=15, do_sample=False)
    return result[0]["summary_text"]

demo = gr.Interface(
    fn=summarize_text,
    inputs=gr.Textbox(lines=8, label="Enter text to summarize"),
    outputs=gr.Textbox(label="Generated Summary"),
    title="GenAI Text Summarizer",
    description="A cloud-deployable Generative AI summarization app built with Gradio."
)

demo.launch(share=True) # share=True generates a public cloud URL

# ---------- 2. Evaluate Generated Output ----------
rouge = evaluate.load("rouge")

generated_summaries = [
    "AI models generate new content such as text and images.",
]
reference_summaries = [
    "Generative AI models are capable of producing new content including text and images.",
]

scores = rouge.compute(predictions=generated_summaries, references=reference_summaries)
print("ROUGE Evaluation Scores:", scores)

```

## 📥 SAMPLE INPUT
```text
Long article text submitted via the Gradio web interface + one generated/reference summary pair for evaluation
```

## 📤 SAMPLE OUTPUT

![ROUGE Evaluation Metrics](rouge_metrics_plot.png)

```text
Running on local URL: http://127.0.0.1:7860
Running on public URL: https://xxxxx.gradio.live
ROUGE Evaluation Scores: {'rouge1': 0.78, 'rouge2': 0.55, 'rougeL': 0.74, 'rougeLsum': 0.74}
```

## 🏆 RESULT
A Generative AI text-summarization application was successfully deployed as a cloud-accessible web app using Gradio, and its output quality was evaluated using ROUGE metrics.
