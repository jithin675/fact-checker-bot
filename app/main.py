import streamlit as st
import time
from detector import ClaimDetector
from retriever import EvidenceRetriever
from generator import RAGenerator

# We use st.cache_resource so the heavy AI models only load ONCE
# when the app starts, rather than every time you click the button!
@st.cache_resource
def load_models():
    detector = ClaimDetector()
    retriever = EvidenceRetriever()
    generator = RAGenerator()
    return detector, retriever, generator

def main():
    st.set_page_config(page_title="Fact-Check Bot", page_icon="🤖", layout="centered")
    
    st.title("🤖 Fact-Check & Q&A Social Media Bot")
    st.write("Paste a social media post below to verify its claims!")

    # Load models
    with st.spinner("Loading AI Models... (This only happens once on startup!)"):
        detector, retriever, generator = load_models()

    # User Input
    user_input = st.text_area(
        "Social Media Post:", 
        height=100, 
        placeholder="e.g., The Great Wall of China is visible from space."
    )

    # Trigger Pipeline
    if st.button("Fact-Check This!", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text to fact-check.")
            return
            
        # Beautiful UI status container
        with st.status("Analyzing input...") as status:
            
            # --- STEP 1: Claim Detection ---
            st.write("🕵️ Checking if this is a factual claim...")
            is_claim = detector.detect(user_input)
            
            if not is_claim:
                status.update(label="Analysis Complete", state="complete")
                st.info("👋 **Bot says:** This looks like a personal opinion, emotion, or an unverifiable statement. I can only fact-check objective claims!")
                return
                
            # --- STEP 2: Evidence Retrieval ---
            st.write("🔍 Factual claim detected! Searching Wikipedia for evidence...")
            start_time = time.time() # Start stopwatch for performance metric!
            evidence = retriever.retrieve(user_input)
            
            # --- STEP 3: RAG Generation ---
            st.write("🧠 Reading evidence and analyzing logic...")
            result = generator.analyze_claim(user_input, evidence)
            
            end_time = time.time()
            latency = end_time - start_time
            status.update(label=f"Fact-Check Complete (Latency: {latency:.2f} seconds)", state="complete")

        # --- FINAL OUTPUT ---
        st.divider()
        st.subheader("📊 Fact-Check Results")
        
        # Color code the answer dynamically
        if result["answer"] == "True":
            color = "green"
        elif result["answer"] == "False":
            color = "red"
        else:
            color = "orange"
            
        st.markdown(f"**Assessment:** :{color}[**{result['answer']}**]")
        st.markdown(f"**Confidence Score:** {result['confidence'] * 100:.1f}%")
        st.markdown(f"**Reasoning:** {result['reasoning']}")
        
        # Expandable box for explainability
        with st.expander("Show Evidence Source"):
            st.write(f"**Most Relevant Sentence:** *\"{result['top_evidence']}\"*")
            st.markdown("---")
            st.write(f"**Full Wikipedia Summary:**\n{evidence}")

if __name__ == "__main__":
    main()
