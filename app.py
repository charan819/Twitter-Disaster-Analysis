"""Local demo: both models side by side. Run: python app.py"""
import gradio as gr

from src.models import load_baseline, load_transformer

CLASSIFIERS = [load_baseline(), load_transformer()]
MAX_WORDS = 60
EXAMPLES = [
    "Forest fire spreading near the highway, residents told to evacuate now",
    "This new album is straight fire, I am dead",
    "Magnitude 6.1 earthquake hits off the coast, no tsunami warning issued",
    "My inbox is a disaster area after the holidays",
]


MIN_POINTS = 1.0  # smaller changes are not worth naming


def summarize(influence):
    """Name the words that move P(disaster) the most, in percentage points."""
    ranked = sorted(influence, key=lambda item: abs(item[1]), reverse=True)[:3]
    named = [f"**{word.strip()}** {change * 100:+.1f}" for word, change in ranked
             if abs(change) * 100 >= MIN_POINTS]
    if not named:
        return "No single word changes the score by 1 point or more."
    return "Most influential words (points): " + ", ".join(named)


def explain(classifier, text):
    """Verdict plus each word's influence: the drop in P(disaster) when it is removed."""
    words = text.split()[:MAX_WORDS]
    variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    p = classifier.proba(variants)
    disaster = bool(p[0] >= classifier.threshold)
    verdict = (f"### {'Disaster' if disaster else 'Not a disaster'}\n"
               f"P(disaster) = {p[0]:.1%} (decision threshold {classifier.threshold:.1%})")
    highlights = [(word + " ", float(p[0] - without)) for word, without in zip(words, p[1:])]
    return f"{verdict}\n\n{summarize(highlights)}", highlights


def classify(text):
    if not text or not text.strip():
        return ["Enter a tweet.", []] * len(CLASSIFIERS)
    return [out for c in CLASSIFIERS for out in explain(c, text)]


with gr.Blocks(title="Disaster tweet classifier") as demo:
    gr.Markdown("# Disaster tweet classifier\nIs a tweet reporting a real disaster? "
                "A research demo, not for emergency use.\n\n"
                "Highlights: **red** words raise the disaster score, **blue** words lower it.")
    box = gr.Textbox(label="Tweet", lines=3, max_length=500)
    button = gr.Button("Classify", variant="primary")
    outputs = []
    with gr.Row():
        for c in CLASSIFIERS:
            with gr.Column():
                gr.Markdown(f"## {c.name}")
                outputs.append(gr.Markdown())
                outputs.append(gr.HighlightedText(label="Word influence: how much each word changes "
                                                        "P(disaster)", show_legend=False))
    gr.Examples(EXAMPLES, inputs=box)
    button.click(classify, box, outputs)
    box.submit(classify, box, outputs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
