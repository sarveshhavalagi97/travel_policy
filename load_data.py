import os
import json
import re  # Import the regular expression module
from pymongo import MongoClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from bson.objectid import ObjectId
from bson.errors import InvalidId

# --- Set up Google API Key ---
# Make sure to set your GOOGLE_API_KEY as an environment variable
os.environ["GOOGLE_API_KEY"] = "AIzaSyBflj7ynzlphiiIC1A5FZKMCCDl2tkj9LE"

# --- Connection to MongoDB ---
try:
    client = MongoClient('mongodb+srv://sarvesh1997:Parthi2025@cluster0.kc4h1f2.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0')
    db = client['chatbot_db'] # Adjusted to your database name
    collection_element = db['tp_elements']
    collection_policyconstraints = db['tp_policyconstraints']
    collection_track = db['tp_track']
    print("Successfully connected to MongoDB for chatbot.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    exit()

# --- Initialize the Language Model ---
try:
    llm = ChatGoogleGenerativeAI(model="models/gemini-1.5-flash")
except Exception as e:
    print(f"Error initializing the language model: {e}")
    print("Please ensure your Google API key is set correctly.")
    exit()

# --- NEW: Function to extract an ID from the user's text ---
def extract_id_from_text(text):
    """
    Uses a regular expression to find a 24-character hexadecimal string,
    which is the standard format for a MongoDB ObjectId.
    """
    # This regex looks for a sequence of 24 characters that are digits (0-9) or letters (a-f)
    match = re.search(r'\b[0-9a-f]{24}\b', text, re.IGNORECASE)
    if match:
        return match.group(0)  # Return the found ID string
    return None # Return None if no ID pattern is found

# --- FINAL, ROBUST search function ---
def search_travel_policy_data(user_input_text):
    """
    Searches across collections using both a text search and a specific ID search.
    It extracts a potential ID from the user's input and handles both string and ObjectId formats.
    """
    results = {}
    
    # Step 1: Extract a potential ID from the user's full query text.
    extracted_id = extract_id_from_text(user_input_text)

    def build_mongo_query(text_field_name, full_query, id_string):
        """Helper function to build a robust MongoDB query."""
        # Start with the text search condition
        conditions = [{text_field_name: {"$regex": full_query, "$options": "i"}}]
        
        # If an ID was extracted, add conditions to search for it
        if id_string:
            # Condition 1: Check if the _id matches the ID as a STRING
            conditions.append({"_id": id_string})
            # Condition 2: Check if the _id matches the ID as an OBJECTID
            # This try/except block prevents errors if the string isn't a valid ObjectId format
            try:
                conditions.append({"_id": ObjectId(id_string)})
            except InvalidId:
                pass 
        
        # Return a query that finds documents matching ANY of the conditions
        return {"$or": conditions}

    # --- Search in tp_elements ---
    element_query = build_mongo_query("RuleName", user_input_text, extracted_id)
    element_results = list(collection_element.find(element_query))
    if element_results:
        results['elements'] = []
        for res in element_results:
            res['_id'] = str(res['_id'])
            results['elements'].append(res)

    # --- Search in tp_policyconstraints ---
    policy_query = build_mongo_query("Name", user_input_text, extracted_id)
    policy_results = list(collection_policyconstraints.find(policy_query))
    if policy_results:
        results['policy_constraints'] = []
        for res in policy_results:
            res['_id'] = str(res['_id'])
            # (Your logic for finding related items goes here)
            results['policy_constraints'].append(res)

    # --- Search in tp_track ---
    track_query = build_mongo_query("Name", user_input_text, extracted_id)
    track_results = list(collection_track.find(track_query))
    if track_results:
        results['tracking_policies'] = []
        for res in track_results:
            res['_id'] = str(res['_id'])
            results['tracking_policies'].append(res)

    return results

# --- LangChain setup (remains the same) ---
prompt_template = """
You are a helpful assistant that answers questions about travel policy data based on the provided context.
The context is retrieved from a MongoDB database and contains information from three collections: 'tp_element', 'tp_policyconstraints', and 'tp_track'.

Context:
{context}

Based on this context, please answer the following question:
Question: {question}

If the context is empty, please state that you couldn't find any relevant information.
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
llm_chain = prompt | llm | StrOutputParser()

# --- Chat Loop (remains the same) ---
def start_chat():
    print("Travel Policy Chatbot is ready. Type 'exit' to quit.")
    while True:
        user_query = input("You: ")
        if user_query.lower() == 'exit':
            break

        context_data = search_travel_policy_data(user_query)

        if not context_data:
            print("Chatbot: I couldn't find any information related to your query.")
            continue

        context_str = json.dumps(context_data, indent=2)

        try:
            response = llm_chain.invoke({"context": context_str, "question": user_query})
            print(f"Chatbot: {response}")
        except Exception as e:
            print(f"An error occurred while getting the response from the language model: {e}")

if __name__ == "__main__":
    start_chat()