from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_name = "facebook/bart-large-cnn" #a example model for summarization
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

#taking input from the user
text = input("Enter your text: ")

inputs = tokenizer.encode("summarize: " + text, return_tensors="pt", max_length=512, truncation=True)

#generate the summary
summary_ids = model.generate(inputs, max_length=50, min_length=25, length_penalty=2.0, num_beams=4, early_stopping=True)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print("\n--- Summary ---\n")
print(summary)