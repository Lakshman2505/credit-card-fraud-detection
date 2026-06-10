import uvicorn
import os

if __name__ == "__main__":
    print("Starting GuardianAI Fraud Detection Server...")
    print("Open your browser and navigate to http://127.0.0.1:8000")
    
    # Run the application
    uvicorn.run("src.backend:app", host="127.0.0.1", port=8000, reload=True)
