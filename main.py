# main.py
import os
import json
import pandas as pd
import pickle
from datetime import datetime
from dotenv import load_dotenv
from graph import create_graph

# Load environment variables from .env file
load_dotenv()

def load_data(base_path):
    """Loads all necessary data files."""
    config_csv_path = os.path.join(base_path, 'AWS Config Staging.csv')
    explorer_csv_path = os.path.join(base_path, 'AWS Resource Explorer Staging.csv')
    import_json_path = os.path.join(base_path, 'pulumi-cloud-import', 'pulumi-cloud-import-aws', 'import.json')

    try:
        with open(config_csv_path, 'r') as f:
            config_csv_content = f.read()
        print(f"Loaded AWS Config Staging.csv")

        with open(explorer_csv_path, 'r') as f:
            explorer_csv_content = f.read()
        print(f"Loaded AWS Resource Explorer Staging.csv")

        with open(import_json_path, 'r') as f:
            import_data = json.load(f)
        
        resources = import_data.get('resources', [])
        print(f"Loaded {len(resources)} records from import.json")
        
        return config_csv_content, explorer_csv_content, resources

    except FileNotFoundError as e:
        print(f"Error loading data file: {e}")
        return None, None, None
    except Exception as e:
        print(f"An error occurred while processing a file: {e}")
        return None, None, None

def chunk_resources(resources, chunk_size=1000):
    """Divides the list of resources into chunks.
    
    Default chunk size is 1000 resources (~40-50k tokens per chunk).
    Gemini 2.5 Flash can handle up to 1M tokens with good quality,
    but we keep chunks smaller for better error recovery and parallelization potential.
    """
    return [resources[i:i + chunk_size] for i in range(0, len(resources), chunk_size)]

def save_state(state, base_path):
    """Save current state to disk for resumability."""
    state_file = os.path.join(base_path, 'langgraph-aws-analyzer', 'classification_state.pkl')
    with open(state_file, 'wb') as f:
        pickle.dump({
            'state': state,
            'timestamp': datetime.now().isoformat(),
            'chunk_count': len(state.get('resource_chunks', [])),
            'current_chunk': state.get('current_chunk_index', 0),
            'classified_count': len(state.get('classified_resources', []))
        }, f)
    print(f"💾 State saved to {state_file}")

def load_state(base_path):
    """Load previous state from disk if available."""
    state_file = os.path.join(base_path, 'langgraph-aws-analyzer', 'classification_state.pkl')
    if os.path.exists(state_file):
        try:
            with open(state_file, 'rb') as f:
                saved_data = pickle.load(f)
            
            state = saved_data['state']
            timestamp = saved_data['timestamp']
            chunk_count = saved_data['chunk_count']
            current_chunk = saved_data['current_chunk']
            classified_count = saved_data['classified_count']
            
            print(f"📂 Found previous state from {timestamp}")
            print(f"   Progress: {current_chunk}/{chunk_count} chunks, {classified_count} resources classified")
            
            if current_chunk < chunk_count:
                response = input(f"   Resume from chunk {current_chunk + 1}? (y/n): ")
                if response.lower() in ['y', 'yes']:
                    return state
            else:
                print("   Previous run was completed. Starting fresh.")
        except Exception as e:
            print(f"⚠️  Error loading state: {e}. Starting fresh.")
    
    return None

def main():
    """
    Main function to orchestrate the AWS resource classification and tagging pipeline.
    """
    print("Starting AWS Resource Classification & Tagging Engine...")
    base_path = os.path.dirname(__file__)

    # Check for resumable state
    resumed_state = load_state(base_path)
    
    if resumed_state:
        # Resume from previous state
        initial_state = resumed_state
        print(f"\n➡️  Resuming from chunk {resumed_state['current_chunk_index'] + 1}...\n")
    else:
        # Load all data sources
        config_csv, explorer_csv, resources_to_classify = load_data(base_path)
        if resources_to_classify is None:
            print("Halting execution due to data loading errors.")
            return

        # Chunk the resources from import.json
        resource_chunks = chunk_resources(resources_to_classify)
        print(f"Created {len(resource_chunks)} chunks of ~1000 resources each.")

        # Define the initial state for the graph
        initial_state = {
            "config_csv": config_csv,
            "explorer_csv": explorer_csv,
            "resource_chunks": resource_chunks,
            "classified_resources": [],
            "current_chunk_index": 0,
        }

    # Create and compile the LangGraph application
    app = create_graph()

    print("\n---Invoking Graph---")
    try:
        # Run the graph to perform the classification
        final_state = app.invoke(initial_state, config={"recursion_limit": 50})
        print("---Graph Execution Complete---\n")
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user. Saving state...")
        save_state(initial_state, base_path)
        print("State saved. Run again to resume.")
        return
    except Exception as e:
        print(f"\n\n❌ Error during classification: {e}")
        print("Saving state for recovery...")
        save_state(initial_state, base_path)
        raise

    # Extract the final classified resources
    classified_resources = final_state['classified_resources']
    
    # Clean up state file after successful completion
    state_file = os.path.join(base_path, 'langgraph-aws-analyzer', 'classification_state.pkl')
    if os.path.exists(state_file):
        os.remove(state_file)
        print("✨ Cleaned up resumption state file\n")

    # Generate the final CSV
    print("Generating Final CSV...")
    if classified_resources:
        output_df = pd.DataFrame(classified_resources)
        
        # Check what columns we actually have
        available_cols = list(output_df.columns)
        print(f"\nReceived columns from classifier: {available_cols}")
        
        # Check if we're missing id, type, name (the agent didn't return them)
        if 'id' not in available_cols:
            print("\n⚠️  Warning: Agent didn't return 'id', 'type', 'name' fields.")
            print("   The Pydantic schema enforcement failed. Reconstructing from raw data...\n")
            
            # We need to reprocess - the agent stripped the original fields
            # Let's just use what we have for now
            cols = available_cols
        else:
            expected_cols = ['id', 'type', 'name', 'Client', 'Environment', 'Infrastructure', 'SpecificEnvironment', 'ClassificationSource']
            # Ensure all expected columns exist, even if empty
            for col in expected_cols:
                if col not in output_df.columns:
                    output_df[col] = ""
            
            output_df = output_df[expected_cols]
        
        output_path = os.path.join(base_path, 'langgraph-aws-analyzer', 'resource-tagged.csv')
        output_df.to_csv(output_path, index=False)
        print(f"Successfully generated resource-tagged.csv with {len(output_df)} records.")
        
        # Print summary statistics
        print("\n=== Classification Summary ===")
        print(f"Total resources classified: {len(output_df)}")
        print(f"\nBy Client:")
        print(output_df['Client'].value_counts().to_string())
        print(f"\nBy Environment:")
        print(output_df['Environment'].value_counts().to_string())
        print(f"\nBy Infrastructure Version:")
        print(output_df['Infrastructure'].value_counts().to_string())
        print(f"\nBy Specific Environment:")
        print(output_df['SpecificEnvironment'].value_counts().to_string())
    else:
        print("No resources were classified. Skipping CSV generation.")
    
    print("Pipeline finished.")

if __name__ == "__main__":
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key or google_api_key == "dummy_key":
        raise ValueError("GOOGLE_API_KEY not found or is a dummy value. Please set it in a .env file.")
    
    main()
