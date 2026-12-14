# AI Course Recommendation System

A course recommendation prototype built with Sentence-BERT embeddings and cosine similarity. A user can enter a learning interest (for example, “I want to learn AI”) and receive similar courses from the course catalogue.

## Files

- `AI_Course_Recommendation_System.ipynb` — Google Colab notebook with data preparation, embedding generation, recommendations, and a Gradio interface.
- `requirements.txt` — Python packages from the project bundle.

## Run

This notebook was prepared for Google Colab. Open the notebook in Colab, install the listed packages, and provide a course CSV when prompted. The CSV is not included; use a dataset you are allowed to use and check its licence before sharing it.

The notebook needs the course title column, and some later analysis/training cells expect additional course catalogue fields. It downloads the Sentence-BERT model on first use. Run cells in order and adjust the CSV column mappings if your catalogue uses different names.

## Model files and privacy

Generated embeddings and downloaded model weights are created locally while running and are not included here. The original model folder contained a 438 MB model file, so it is excluded from this repository; the notebook can download the model again. Notebook outputs have been cleared before sharing.
