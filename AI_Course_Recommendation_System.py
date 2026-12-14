# Readable Python source exported from AI_Course_Recommendation_System.ipynb
# Run the original notebook in Google Colab for notebook-specific features and data access.

# %% Cell 1
import pandas as pd

from google.colab import files
uploaded = files.upload()  # will open file dialog

# grab first uploaded filename
if len(uploaded) == 0:
    raise SystemExit("No file uploaded. Upload CSV and re-run.")
csv_filename = list(uploaded.keys())[0]
print("Loaded file:", csv_filename)

df = pd.read_csv(csv_filename)
print("Initial rows:", df.shape[0], "columns:", df.shape[1])
display(df.head())


# %% Cell 2
df.info()

# %% Cell 3
df.isnull().sum()

# %% Cell 4
df=df.fillna(0)

# %% Cell 5
df=df.drop_duplicates()

# %% Cell 6
df.info()
df.head()

# %% Cell 7
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# %% Cell 8
data = df[['course_title']]
data.head()

# %% Cell 9
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(data['course_title'].astype('U'))

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
cosine_sim.shape

# %% Cell 10
def recommend(course_title):
    idx = data[data['course_title'] == course_title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]  # top 5 recommendations
    course_indices = [i[0] for i in sim_scores]
    return data['course_title'].iloc[course_indices]

# %% Cell 11
df['course_title'].head(10)

# %% Cell 12
# Make a copy and normalize column names to help with inconsistent column names
df_original = df.copy()
cols_lower = {c: c.strip() for c in df.columns}
print("Column list (original):", list(df.columns))

# Common expected names; try to map if some slightly different names exist
expected = {
    'course_title': ['course_title','title','name'],
    'is_paid': ['is_paid','ispaid','is paid','paid'],
    'published_timestamp': ['published_timestamp','published_at','published','timestamp','published_time'],
    'subject': ['subject','category','domain'],
    'level': ['level','course_level'],
    'price': ['price','cost'],
    'num_subscribers': ['num_subscribers','num_subs','subscribers'],
    'num_reviews': ['num_reviews','reviews','num_review'],
    'num_lectures': ['num_lectures','lectures','num_lecture'],
    'content_duration': ['content_duration','duration','content_length','total_duration'],
    'description': ['description','course_description']
}

# Function to find actual column name for expected keys
col_map = {}
for key, variants in expected.items():
    found = None
    for v in variants:
        for c in df.columns:
            if c.lower().replace(" ","_") == v.lower().replace(" ","_"):
                found = c
                break
        if found: break
    col_map[key] = found

print("Detected column mapping (None means not found):")
for k,v in col_map.items():
    print(f"  {k}: {v}")


# %% Cell 13
# Convert is_paid variants -> numeric 1/0 in safe manner
col = col_map.get('is_paid')
if col is None:
    print("Warning: is_paid column not found. Creating is_paid=0 (assume free) column.")
    df['is_paid'] = 0
else:
    # map many possible values to 1 or 0
    def map_is_paid(x):
        if pd.isna(x): return np.nan
        if isinstance(x, (int, float)):
            if x==1: return 1
            if x==0: return 0
        s = str(x).strip().lower()
        if s in ('true','t','yes','y','1'):
            return 1
        if s in ('false','f','no','n','0'):
            return 0
        # fallback: if price column exists and >0 -> paid
        return np.nan

    df['is_paid_mapped'] = df[col].apply(map_is_paid)
    # If still NaN, try infer from price > 0
    price_col = col_map.get('price')
    if price_col and price_col in df.columns:
        mask = df['is_paid_mapped'].isna()
        df.loc[mask, 'is_paid_mapped'] = df.loc[mask, price_col].apply(lambda x: 1 if (pd.notna(x) and float(x)>0) else 0)
    # Fill remaining NaN with 0 (assuming free)
    df['is_paid'] = df['is_paid_mapped'].fillna(0).astype(int)
    df.drop(columns=['is_paid_mapped'], inplace=True)
print("is_paid value counts:\n", df['is_paid'].value_counts(dropna=False))


# %% Cell 14
ts_col = col_map.get('published_timestamp')
if ts_col is None or ts_col not in df.columns:
    print("published_timestamp not found. Skipping datetime extraction. If you have a timestamp column, re-run after updating mapping.")
else:
    # coerce to datetime; errors become NaT
    df[ts_col] = pd.to_datetime(df[ts_col], errors='coerce', utc=True)
    # Extract year and month; if NaT, result will be NaN
    df['published_year'] = df[ts_col].dt.year
    df['published_month'] = df[ts_col].dt.month
    # If many NaNs, fill with 0 (or median) to avoid int casting issues
    df['published_year'] = df['published_year'].fillna(0).astype(int)
    df['published_month'] = df['published_month'].fillna(0).astype(int)
    print("Datetime extraction done. Sample:")
    display(df[[ts_col, 'published_year','published_month']].head(5))


# %% Cell 15
# Encode subject (multi-class) — we'll use this as the label for classification
label_col = col_map.get('subject') or 'subject'
if label_col not in df.columns:
    raise RuntimeError("No subject-like column found. For classification we need a label column (subject). Please ensure your CSV has a subject/category column.")
# Fill missing subject strings
df[label_col] = df[label_col].fillna("unknown").astype(str)
le_subject = LabelEncoder()
df['subject_label'] = le_subject.fit_transform(df[label_col])
# Save mapping for later
subject_mapping = dict(zip(le_subject.classes_, le_subject.transform(le_subject.classes_)))
print("Number of classes:", len(le_subject.classes_))
print("Sample mapping (first 10):", dict(list(subject_mapping.items())[:10]))


# %% Cell 16
num_cols = []
for k in ['price','num_subscribers','num_reviews','num_lectures','content_duration']:
    c = col_map.get(k)
    if c and c in df.columns:
        num_cols.append(c)
print("Numeric columns detected:", num_cols)

# Fill NaNs with 0, convert to numeric
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

# Scale (StandardScaler) - create scaled versions to avoid overwriting
from sklearn.preprocessing import StandardScaler
if num_cols:
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df[num_cols])
    for i,c in enumerate(num_cols):
        df[c + "_scaled"] = df_scaled[:,i]
    print("Scaling done. Example head:")
    display(df[[*num_cols, *(c+"_scaled" for c in num_cols)]].head(3))
else:
    print("No numeric columns to scale.")


# %% Cell 17
text_col = col_map.get('course_title') or col_map.get('description') or 'course_title'
if text_col not in df.columns:
    raise RuntimeError("No course_title or description column found. Please ensure CSV contains course titles or descriptions.")
# Create a clean text column
df['text_input'] = df[text_col].fillna("").astype(str)

# For reproducibility, reduce dataset if extremely large (optional)
print("Total rows:", len(df))
display(df[['text_input', label_col, 'subject_label']].head(3))


# %% Cell 18
# Ensure transformers available
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import sklearn

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

df.head()


# %% Cell 19
MODEL_NAME = "roberta-base"   # change to "roberta-large" only if you have more GPU/memory

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(examples):
    return tokenizer(examples["text_input"], padding="max_length", truncation=True, max_length=128)

# Convert to datasets.Dataset
ds = Dataset.from_pandas(df.reset_index(drop=True))
# Keep only columns needed to avoid HF warnings
ds = ds.remove_columns([c for c in ds.column_names if c not in ['text_input','subject_label'] + (num_cols or []) + ['is_paid'] + ['published_year','published_month'] if c in ds.column_names])
# Tokenize (batched)
ds = ds.map(lambda x: tokenize_fn(x), batched=True, remove_columns=['text_input'])
# Rename label column
ds = ds.rename_column('subject_label', 'labels')

# Train/test split
split = ds.train_test_split(test_size=0.15, seed=42)
train_ds = split['train']
eval_ds = split['test']
print("Train size:", len(train_ds), "Eval size:", len(eval_ds))


# %% Cell 20
num_labels = len(le_subject.classes_)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_labels)

# Freeze all Roberta parameters first to speed up, then unfreeze last 2 layers + classifier
for param in model.roberta.parameters():
    param.requires_grad = False

# Unfreeze last two encoder layers
for i in [-1, -2]:
    for param in model.roberta.encoder.layer[i].parameters():
        param.requires_grad = True

# Ensure classifier head is trainable
for param in model.classifier.parameters():
    param.requires_grad = True

print("Model loaded. Trainable parameters example (last layers):")
count_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
count_total = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {count_train} / {count_total}")


# %% Cell 21
# Notebook-only command: !pip install --upgrade transformers


# %% Cell 22
evaluation_strategy="epoch"
training_args = TrainingArguments(
    output_dir="./roberta_results",
    eval_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
)



# %% Cell 23
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(labels, preds)
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm.tolist()
    }

training_args = TrainingArguments(
    output_dir="./roberta_results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=50,
    fp16=torch.cuda.is_available()
)


# %% Cell 24
import os
os.environ["WANDB_DISABLED"] = "true"


# %% Cell 25
 #TrainingArguments & Trainer
from transformers import IntervalStrategy

training_args = TrainingArguments(
    output_dir="./roberta_results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    push_to_hub=False,
    logging_steps=50,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    compute_metrics=compute_metrics,
)

# %% Cell 26
metrics = trainer.evaluate(eval_ds)
print("Evaluation metrics:")
for k,v in metrics.items():
    if k != "eval_confusion_matrix":
        print(f"{k}: {v}")

# If confusion matrix present in metrics (we placed it), print readable form:
cm = metrics.get('eval_confusion_matrix') or metrics.get('confusion_matrix') or metrics.get('eval_confusion_matrix')
if cm is not None:
    import numpy as np
    cm = np.array(cm)
    print("Confusion matrix:\n", cm)


# %% Cell 27
# Create sentence embeddings using the base Roberta model (mean pooling)
from transformers import AutoModel

embed_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
tokenizer_embed = tokenizer

def get_embeddings(texts, batch_size=32):
    embed_model.eval()
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer_embed(batch, padding=True, truncation=True, return_tensors='pt', max_length=128).to(device)
        with torch.no_grad():
            out = embed_model(**enc, return_dict=True)
            last_hidden = out.last_hidden_state  # (batch, seq_len, hidden)
            mask = enc['attention_mask'].unsqueeze(-1).expand(last_hidden.size()).float()
            summed = (last_hidden * mask).sum(1)
            counts = mask.sum(1)
            mean_pooled = summed / counts.clamp(min=1e-9)
            embeddings.append(mean_pooled.cpu().numpy())
    return np.vstack(embeddings)

# Build embeddings for all course titles (this may take time)
texts = df['text_input'].tolist()
embs = get_embeddings(texts)
print("Embeddings shape:", embs.shape)

# Similarity function
from sklearn.metrics.pairwise import cosine_similarity
sim_matrix = cosine_similarity(embs, embs)

def recommend_by_index(idx, top_n=5):
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    for i, s in scores:
        print(f"{i} | {df.iloc[i].get(col_map.get('course_title') or 'course_title','') if False else df.iloc[i]['text_input'][:120]}  --- sim={s:.3f}")


# %% Cell 28
# Save model locally to folder (zipped or push to Drive if needed)
model.save_pretrained("./roberta_finetuned")
tokenizer.save_pretrained("./roberta_tokenizer")
# Save label encoder mapping
import json
# Convert numpy.int64 values to standard Python int for JSON serialization
subject_mapping_serializable = {k: int(v) for k, v in subject_mapping.items()}
with open("subject_label_mapping.json","w") as f:
    json.dump(subject_mapping_serializable, f, indent=2)
print("Saved model, tokenizer and label mapping.")

# %% Cell 29
# Notebook-only command: !pip install -q sentence-transformers gradio


# %% Cell 30
from google.colab import files
uploaded = files.upload()

import pandas as pd
df = pd.read_csv(list(uploaded.keys())[0])
df.head()


# %% Cell 31
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-mpnet-base-v2')


# %% Cell 32
df = df.dropna(subset=["course_title"])

df = df.reset_index(drop=True)

df.head()


# %% Cell 33
course_titles = df["course_title"].astype(str).tolist()

embeddings = model.encode(course_titles, show_progress_bar=True)


# %% Cell 34
similarity_matrix = cosine_similarity(embeddings)


# %% Cell 35
def recommend_courses(user_input, top_n=5):
    user_embedding = model.encode([user_input])

    similarities = cosine_similarity(user_embedding, embeddings)[0]

    top_indices = similarities.argsort()[-top_n:][::-1]

    print("✅ Recommended Courses:\n")
    for idx in top_indices:
        print("•", df.iloc[idx]["course_title"])


# %% Cell 36
recommend_courses("I want to learn Artificial Intelligence")


# %% Cell 37
df = df.dropna(subset=["course_title"])
df["course_title"] = df["course_title"].astype(str)
df.head()


# %% Cell 38
import pickle
import os

os.makedirs("model", exist_ok=True)

with open("model/course_embeddings.pkl", "wb") as f:
    pickle.dump(embeddings, f)

df.to_csv("model/courses_used.csv", index=False)

# %% Cell 39
from sklearn.metrics.pairwise import cosine_similarity

def recommend_courses(user_input, top_n=5):
    user_embedding = model.encode([user_input])
    similarities = cosine_similarity(user_embedding, course_embeddings)[0]

    top_indices = similarities.argsort()[-top_n:][::-1]

    results = df.iloc[top_indices][["course_title", "subject", "level"]]
    return results


# %% Cell 40

# Notebook-only command: !pip install -q sentence-transformers

#  Imports
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

#  Load dataset (ensure df exists, else load)
if 'df' not in globals():
    # replace filename if different
    df = pd.read_csv("courses_dataset.csv")

# Ensure course_title column exists
if 'course_title' not in df.columns:
    raise ValueError("Column 'course_title' not found in dataframe. Check your CSV or column name.")

# Fill missing titles (safe guard)
df['course_title'] = df['course_title'].fillna('').astype(str)

#  Choose SBERT model (recommended: 'all-mpnet-base-v2' or 'paraphrase-MiniLM-L6-v2')
SBERT_MODEL = "all-mpnet-base-v2"   # change to 'paraphrase-MiniLM-L6-v2' if you prefer smaller model

#  Load SBERT model (this will download model first time)
print("Loading SBERT model:", SBERT_MODEL)
model = SentenceTransformer(SBERT_MODEL)

#  Precompute or load embeddings for dataset
EMB_FILE = "course_title_embeddings.npy"

if os.path.exists(EMB_FILE):
    print("Loading saved course embeddings from", EMB_FILE)
    course_emb = np.load(EMB_FILE)
    # safety check
    if course_emb.shape[0] != len(df):
        print("Saved embeddings length mismatch. Recomputing embeddings.")
        course_emb = model.encode(df['course_title'].tolist(), show_progress_bar=True, convert_to_numpy=True)
        np.save(EMB_FILE, course_emb)
else:
    print("Computing embeddings for course titles (this may take a moment)...")
    course_emb = model.encode(df['course_title'].tolist(), show_progress_bar=True, convert_to_numpy=True)
    np.save(EMB_FILE, course_emb)
print("Embeddings ready. Shape:", course_emb.shape)

#  Recommendation function (robust)
def recommend_courses(user_text, top_n=5):
    # input checks
    if not isinstance(user_text, str):
        raise ValueError("Input must be a string describing interest (e.g., 'I want to learn AI').")
    if user_text.strip() == "":
        return {"error": "Empty input. Please type your interest (e.g., 'I want to learn AI')."}

    # compute embedding for input
    try:
        q_emb = model.encode([user_text], convert_to_numpy=True)  # shape (1, dim)
    except Exception as e:
        return {"error": f"Failed to compute embedding: {e}"}

    # cosine similarity (1 x N)
    try:
        sims = cosine_similarity(q_emb, course_emb)[0]  # shape (N,)
    except Exception as e:
        return {"error": f"Cosine similarity error: {e}"}

    # get top indices
    top_idx = np.argsort(sims)[::-1][:top_n]

    results = []
    for idx in top_idx:
        results.append({
            "course_title": df.iloc[idx]['course_title'],
            "similarity": float(np.round(sims[idx], 4)),
            # optional: include other metadata if available
            "price": df.iloc[idx].get('price', None),
            "subject": df.iloc[idx].get('subject', None)
        })
    return results

#  Example: test with some inputs
examples = [
    "I want to learn AI and machine learning with Python",
    "Looking for a course on financial modeling and Excel",
    "I want to learn web development and JavaScript"
]

for ex in examples:
    print("\nUser input:", ex)
    out = recommend_courses(ex, top_n=5)
    if isinstance(out, dict) and 'error' in out:
        print("Error:", out['error'])
    else:
        for r in out:
            print("-", r['course_title'], "| sim:", r['similarity'])



# %% Cell 41
# Create model folder
import os
os.makedirs("model", exist_ok=True)

# Import SentenceTransformer and load the model if not already loaded
from sentence_transformers import SentenceTransformer

if 'model' not in globals():
    SBERT_MODEL = "all-mpnet-base-v2"
    model = SentenceTransformer(SBERT_MODEL)

# Save SBERT model
model.save("model/sbert_model")

print("✅ Model saved successfully in model/sbert_model")

# %% Cell 42
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import os

# Ensure df exists, else load it
if 'df' not in globals():
    # Assuming the dataset is available as 'courses_dataset.csv'
    # Adjust filename if necessary
    try:
        df = pd.read_csv("courses_dataset.csv")
    except FileNotFoundError:
        print("Warning: 'courses_dataset.csv' not found. Please ensure the CSV is uploaded or path is correct.")
        # Fallback for demonstration if CSV is missing
        df = pd.DataFrame({'course_title': ['Default Course 1', 'Default Course 2'], 'subject': ['None', 'None'], 'price': [0, 0]})

# Ensure course_title column exists
if 'course_title' not in df.columns:
    raise ValueError("Column 'course_title' not found in dataframe. Check your CSV or column name.")

# Fill missing titles (safe guard)
df['course_title'] = df['course_title'].fillna('').astype(str)

# Choose SBERT model
SBERT_MODEL = "all-mpnet-base-v2"

# Load SBERT model (this will download model first time)
if 'model' not in globals() or not isinstance(model, SentenceTransformer):
    print("Loading SBERT model:", SBERT_MODEL)
    model = SentenceTransformer(SBERT_MODEL)

# Precompute or load embeddings for dataset
EMB_FILE = "course_title_embeddings.npy"

if os.path.exists(EMB_FILE):
    print("Loading saved course embeddings from", EMB_FILE)
    course_emb = np.load(EMB_FILE)
    # safety check
    if course_emb.shape[0] != len(df):
        print("Saved embeddings length mismatch. Recomputing embeddings.")
        course_emb = model.encode(df['course_title'].tolist(), show_progress_bar=True, convert_to_numpy=True)
        np.save(EMB_FILE, course_emb)
else:
    print("Computing embeddings for course titles (this may take a moment)...")
    course_emb = model.encode(df['course_title'].tolist(), show_progress_bar=True, convert_to_numpy=True)
    np.save(EMB_FILE, course_emb)
print("Embeddings ready. Shape:", course_emb.shape)

# Recommendation function (robust)
def recommend_courses(user_text, top_n=5):
    # input checks
    if not isinstance(user_text, str):
        raise ValueError("Input must be a string describing interest (e.g., 'I want to learn AI').")
    if user_text.strip() == "":
        return {"error": "Empty input. Please type your interest (e.g., 'I want to learn AI')."}

    # compute embedding for input
    try:
        q_emb = model.encode([user_text], convert_to_numpy=True)  # shape (1, dim)
    except Exception as e:
        return {"error": f"Failed to compute embedding: {e}"}

    # cosine similarity (1 x N)
    try:
        sims = cosine_similarity(q_emb, course_emb)[0]  # shape (N,)
    except Exception as e:
        return {"error": f"Cosine similarity error: {e}"}

    # get top indices
    top_idx = np.argsort(sims)[::-1][:top_n]

    results = []
    for idx in top_idx:
        results.append({
            "course_title": df.iloc[idx]['course_title'],
            "similarity": float(np.round(sims[idx], 4)),
            # optional: include other metadata if available
            "price": df.iloc[idx].get('price', None),
            "subject": df.iloc[idx].get('subject', None)
        })
    return results


while True:
    user_input = input("Type your interest (or type exit): ")

    if user_input.lower() == "exit":
        print("Exiting...")
        break

    results = recommend_courses(user_input, top_n=5)

    if isinstance(results, dict) and "error" in results:
        print("Error:", results["error"])
    else:
        print("\nTop Recommended Courses:")
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['course_title']}  |  Similarity: {r['similarity']}")

# %% Cell 43
# Notebook-only command: !pip install gradio
import gradio as gr

def gradio_recommend(text):
    results = recommend_courses(text, top_n=5)
    if isinstance(results, dict) and "error" in results:
        return results["error"]

    output = ""
    for i, r in enumerate(results, 1):
        output += f"{i}. {r['course_title']}  (Similarity: {r['similarity']})\n"
    return output

interface = gr.Interface(
    fn=gradio_recommend,
    inputs="text",
    outputs="text",
    title="AI Course Recommendation System",
    description="Type your interest (e.g., I want to learn AI)"
)

interface.launch()


# %% Cell 44
model.save("model/sbert_model")
np.save("model/course_embeddings.npy", course_emb)


# %% Cell 45
import os

os.makedirs("AI_Course_Recommendation/model", exist_ok=True)
os.makedirs("AI_Course_Recommendation/data", exist_ok=True)


# %% Cell 46
from google.colab import drive
drive.mount('/content/drive')

