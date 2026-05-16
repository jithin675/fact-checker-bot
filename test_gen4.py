from transformers import pipeline

classifier = pipeline("zero-shot-classification", model="cross-encoder/nli-deberta-v3-small")

evidence = "It is a common myth that the Great Wall of China can be seen from space with the naked eye."
claim = "The Great Wall of China is visible from space."

# In NLI, we can just feed it directly as a classification!
# Or we can use a dedicated text-classification pipeline.
# For NLI: 
nli_model = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-small")
result = nli_model({"text": evidence, "text_pair": claim})
print(result)

