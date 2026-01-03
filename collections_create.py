import json
from pymongo import MongoClient

# --- Connection to MongoDB ---
try:
    # I see your DB name is 'chatbot_db' from the error, so I've used that.
    # Change 'travel_policy_db' to 'chatbot_db' if that's what you're using.
    client = MongoClient('mongodb+srv://sarvesh1997:Parthi2025@cluster0.zodiqdj.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0')
    db = client['chatbot_db'] # Using the name from your error log
    print("Successfully connected to MongoDB")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    exit()

# --- Collections ---
# I see your collection name is 'tp_elements' from the log, so I've corrected it.
collection_element = db['tp_elements']
collection_policyconstraints = db['tp_policyconstraints']
collection_travelpolicy = db['tp_travelpolicy']
collection_tags = db['tp_tags']
collection_profile = db['tp_profile']
collection_usersegement = db['tp_usersegment']

# --- Function to load data from a JSON file to a collection ---
def load_json_to_collection(file_path, collection):
    try:
        # !!! THIS IS THE FIX !!!
        # Delete all existing documents in the collection first
        print(f"Clearing existing data from {collection.name}...")
        collection.delete_many({})
        print(f"Collection {collection.name} cleared.")

        with open(file_path, 'r') as f:
            data = json.load(f)
            if isinstance(data, list):
                collection.insert_many(data)
            else:
                collection.insert_one(data)
        print(f"Successfully loaded data from {file_path} into {collection.name}")
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
    except json.JSONDecodeError:
        print(f"Error: The file {file_path} is not a valid JSON file.")
    except Exception as e:
        print(f"An error occurred while loading data from {file_path}: {e}")

# --- Load the data ---
# I noticed your first JSON file is tp_elements.json from the log, so I've corrected the filename
load_json_to_collection('tp_elements.json', collection_element)
load_json_to_collection('tp_policyconstraints.json', collection_policyconstraints)
load_json_to_collection('tp_travelpolicy.json', collection_travelpolicy)
load_json_to_collection('tp_tags.json', collection_tags)
load_json_to_collection('tp_profile.json', collection_profile)
load_json_to_collection('tp_usersegment.json', collection_usersegement)

# --- Close the connection ---
client.close()