from sentence_transformers import SentenceTransformer, util

#Load a model that understands both Arabic and English
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

#Our Database of Qatari Cultural Items
culture_db = [
    {
        "title": "Traditional Ardha Dance",
        "content": "Traditional Ardha dance performed at Qatar National Day",
        "image": "https://visitqatar.com" 
    },
    {
        "title": "Pearl Diving Dhows",
        "content": "Historical dhow boats used for pearl driving in the Arabian Gulf",
        "image": "https://visitqatar.com"
    }
]

#The User's Search (Tehy can type in English and Arabic Both)
user_search = "لرقص في قطرr"

#Convert everything into "AI numbers"(Embeddings)
db_embeddings = model.encode(culture_db)
search_embedding = model.encode(user_search)

#Find the best match
hits = util.semantic_search(search_embedding, db_embeddings, top_k=1)

print(f"Top Match: {culture_db[hits[0][0]['corpus_id']]}")