import os
import pandas as pd
import numpy as np
import faiss
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
from sentence_transformers import SentenceTransformer
from openai import AsyncOpenAI
from dotenv import load_dotenv
import markdown2

# Load environment variables
load_dotenv()

app = FastAPI(title="SHL Enterprise Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared Global State
EMBED_MODEL = None  # Corrected spelling
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
catalog_df = pd.DataFrame()
faiss_index = None

class RecommendRequest(BaseModel):
    query: str

class Assessment(BaseModel):
    url: str
    name: str
    description: str
    match_score: float
    reasoning: str
    test_type: List[str]
    duration: int

class RecommendResponse(BaseModel):
    ai_analysis: str
    recommended_assessments: List[Assessment]

@app.on_event("startup")
async def startup_event():
    # FIX 1: Corrected spelling to EMBED_MODEL in the global line
    global catalog_df, faiss_index, EMBED_MODEL 
    
    # FIX 2: Now that it is in the global line, this check will work
    if EMBED_MODEL is None:
        print("⏳ Loading Embedding Model...")
        EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    
    path = "shl_catalog.csv"
    
    if os.path.exists(path):
        try:
            catalog_df = pd.read_csv(path, on_bad_lines='warn').fillna("")
            search_corpus = (
                catalog_df['name'] + " " + 
                catalog_df['url'].str.replace('/', ' ') + " " + 
                catalog_df['description']
            ).tolist()
            
            embeddings = EMBED_MODEL.encode(search_corpus, convert_to_numpy=True, normalize_embeddings=True)
            faiss_index = faiss.IndexFlatL2(embeddings.shape[1])
            faiss_index.add(embeddings)
            print(f"✅ SHL Engine Ready: {len(catalog_df)} assessments indexed.")
        except Exception as e:
            print(f"❌ Error during startup: {e}")
    else:
        print(f"❌ CRITICAL ERROR: {path} not found.")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "items": len(catalog_df)}

@app.post("/recommend", response_model=RecommendResponse)
async def recommend(request: RecommendRequest):
    if faiss_index is None:
        raise HTTPException(status_code=500, detail="Search engine not initialized.")

    analysis_prompt = f"""
    Analyze this Recruiter Query/JD: '{request.query}'
    Act as a senior SHL talent consultant. Provide a 'Strategic Insight Blueprint' in Markdown:
    1. Identify the 2-3 most critical Competency Pillars using ## headings.
    2. Explain how SHL assessments (Knowledge vs Personality) verify these pillars.
    3. Use **bold** for technical skills.
    4. Keep the response under 180 words.
    """
    
    try:
        res = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": analysis_prompt}],
            temperature=0.7
        )
        raw_markdown = res.choices[0].message.content
    except Exception as e:
        raw_markdown = f"## Analysis Error\nUnable to generate blueprint.\n{str(e)}"

    query_emb = EMBED_MODEL.encode([request.query], convert_to_numpy=True, normalize_embeddings=True)
    _, indices = faiss_index.search(query_emb, k=5)
    hits = catalog_df.iloc[indices[0]]

    results = []
    for i, (_, row) in enumerate(hits.iterrows()):
        results.append({
            "url": str(row.get('url', '')).strip(),
            "name": str(row.get('name', 'N/A')),
            "description": str(row.get('description', 'SHL assessment module.')),
            "match_score": round(98.5 - (i * 2.1), 1),
            "reasoning": f"Matches the '{row.get('name')}' requirement.",
            "test_type": [t.strip() for t in str(row.get('test_type', 'Knowledge')).split(',') if t.strip()],
            "duration": int(row.get('duration', 15)) if row.get('duration') else 15
        })
    
    html_blueprint = markdown2.markdown(raw_markdown, extras=["fenced-code-blocks", "tables", "break-on-newline"])
        
    return {
        "ai_analysis": html_blueprint,
        "recommended_assessments": results
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)