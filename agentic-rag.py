import os
import sys
from dotenv import load_dotenv
from collections import deque
import json

# Updated LangChain imports (avoiding deprecated ones)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool, BaseTool
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
import requests

# Your existing imports
from utils.create_embeding import embed_text_runnable
from utils.qdrant import upload_qdrant_runnable, rag_query_runnable
from utils.log import setup_logger
from utils.llm import build_prompt, get_groq_response

MAX_TURNS = 10
chat_history = deque(maxlen=MAX_TURNS)

# --------------------------------
# ⚙️ Setup
# --------------------------------
logger = setup_logger(__name__)
load_dotenv()

# Your existing RAG pipeline
rag_pipeline = (
    embed_text_runnable()
    | upload_qdrant_runnable()
)
query_pipe = rag_query_runnable()

# --------------------------------
# 🌤️ Weather Tool
# --------------------------------

def get_weather_by_coords(lat, lon, api_key=None):
    """Fetch weather data from OpenWeatherMap using latitude and longitude."""
    if not api_key:
        api_key = os.getenv("OPEN_WEATHER_API")
    if not api_key:
        raise ValueError("API KEY MISSING")

    base_url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        data = response.json()

        return {
            "city": data["name"],
            "temp": round(data["main"]["temp"]),
            "condition": data["weather"][0]["main"],
            "description": data["weather"][0]["description"],
            "feels_like": round(data["main"]["feels_like"]),
            "humidity": data["main"]["humidity"],
            "wind_speed": data["wind"]["speed"]
        }
    except requests.RequestException as e:
        print("Error fetching weather:", e)
        return None

def get_current_location():
    """Get current location using IP-based geolocation."""
    try:
        response = requests.get("http://ip-api.com/json/")
        response.raise_for_status()
        data = response.json()
        return data.get("lat"), data.get("lon"), data.get("city")
    except Exception as e:
        print("Error fetching current location:", e)
        return None, None, None

@tool
def get_weather_for_current_location(query: str = "current weather") -> str:
    """
    Fetches the current weather for your location automatically.
    Use this tool when user asks about weather conditions, temperature, humidity, etc.
    
    Args:
        query: The weather query from user
    
    Returns:
        String with current weather information
    """
    lat, lon, city = get_current_location()
    if not lat or not lon:
        return "Error: Could not detect your location for weather data."
    
    weather_data = get_weather_by_coords(lat, lon)
    if weather_data:
        return f"""Current weather in {weather_data['city']}:
🌡️ Temperature: {weather_data['temp']}°C (feels like {weather_data['feels_like']}°C)
☁️ Condition: {weather_data['condition']} - {weather_data['description']}
💧 Humidity: {weather_data['humidity']}%
💨 Wind Speed: {weather_data['wind_speed']} m/s"""
    else:
        return "Error: Could not fetch weather data at this time."

# --------------------------------
# 📚 RAG Tool
# --------------------------------

@tool
def dataset_query(query: str) -> str:
    """
    Search and answer questions from the uploaded dataset.
    Use this tool for agriculture, farming, crop-related questions,
    or any domain-specific queries related to the ingested data.
    
    Args:
        query: The question to search in the dataset
        
    Returns:
        Answer based on the dataset content
    """
    try:
        # Get global variables (we'll pass these in later)
        qdrant_client = globals().get('QDRANT_CLIENT')
        collection_name = globals().get('COLLECTION_NAME')
        
        if not qdrant_client or not collection_name:
            return "Error: Dataset not properly initialized. Please restart the system."
        
        query_inputs = {
            "qdrant_client": qdrant_client,
            "collection_name": collection_name,
            "query": query,
            "history": list(chat_history)
        }
        
        response = query_pipe.invoke(query_inputs)
        retrieved_chunks = response["contexts"]
        
        # Build prompt and get LLM response
        prompt_template = build_prompt(query, retrieved_chunks)
        prompt_text = prompt_template.format()
        answer = get_groq_response(prompt_text)
        
        # Add context info
        context_info = f"\\n\\n📚 Based on {len(retrieved_chunks)} relevant sources from the dataset."
        return f"{answer}{context_info}"
        
    except Exception as e:
        return f"Error querying dataset: {str(e)}"

# --------------------------------
# 🤖 Agent Setup (Simplified)
# --------------------------------

def create_simple_agent(qdrant_client, collection_name):
    """Create a simple agent using ReAct pattern"""
    
    # Store globally for tool access
    globals()['QDRANT_CLIENT'] = qdrant_client
    globals()['COLLECTION_NAME'] = collection_name
    
    # Initialize LLM
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0.3
    )
    
    # Create tools list
    tools = [dataset_query, get_weather_for_current_location]
    
    # Create a simple ReAct prompt
    prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant with access to two main tools:

1. **dataset_query** - Use this for agriculture, farming, crop-related questions, or any questions that might be answered by the uploaded dataset/documents.

2. **get_weather_for_current_location** - Use this when users ask about current weather conditions, temperature, humidity, etc.

Guidelines:
- For farming/agriculture/crop questions → Use dataset_query tool
- For weather questions → Use get_weather_for_current_location tool
- You can use both tools in a single response if needed
- Always provide helpful, detailed responses

You have access to the following tools: {tool_names}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Question: {input}
{agent_scratchpad}
""")
    
    # Try to get ReAct prompt from hub, fallback to custom if not available
    try:
        react_prompt = hub.pull("hwchase17/react")
    except:
        react_prompt = prompt
    
    # Create agent
    agent = create_react_agent(llm, tools, react_prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
    
    return agent_executor

# --------------------------------
# 💬 Manual Tool Routing (Alternative)
# --------------------------------

def manual_tool_routing(query: str, qdrant_client, collection_name):
    """Simple manual routing as fallback"""
    
    # Store for tool access
    globals()['QDRANT_CLIENT'] = qdrant_client
    globals()['COLLECTION_NAME'] = collection_name
    
    # Simple keyword-based routing
    weather_keywords = ['weather', 'temperature', 'rain', 'sunny', 'cloudy', 'humidity', 'wind', 'forecast']
    
    query_lower = query.lower()
    is_weather_query = any(keyword in query_lower for keyword in weather_keywords)
    
    try:
        if is_weather_query:
            print("🌤️ Detected weather query, fetching weather data...")
            return get_weather_for_current_location.invoke({"query": query})
        else:
            print("📚 Detected dataset query, searching knowledge base...")
            return dataset_query.invoke({"query": query})
    except Exception as e:
        return f"Error processing query: {str(e)}"

# --------------------------------
# 💬 Enhanced Chat Loop
# --------------------------------

def agent_chat_loop(qdrant_client, collection_name):
    """Chat loop with fallback routing"""
    
    print("\\n🤖 AI Agent initialized with RAG and Weather capabilities!")
    print("💬 You can ask about:")
    print("   📚 Dataset/Agriculture questions")
    print("   🌤️  Current weather")
    print("\\n💬 Type 'exit' to quit.\\n")
    
    # Try to create agent, fallback to manual routing
    try:
        agent_executor = create_simple_agent(qdrant_client, collection_name)
        use_agent = True
        print("✅ Using intelligent agent routing")
    except Exception as e:
        print(f"⚠️ Agent creation failed, using manual routing: {e}")
        use_agent = False
    
    while True:
        query = input("🧠 Ask your query: ").strip()
        if query.lower() in {"exit", "quit"}:
            print("👋 Goodbye!")
            break

        try:
            if use_agent:
                # Try agent first
                try:
                    response = agent_executor.invoke({"input": query})
                    answer = response["output"]
                except Exception as e:
                    print(f"⚠️ Agent failed, falling back to manual routing: {e}")
                    answer = manual_tool_routing(query, qdrant_client, collection_name)
            else:
                # Use manual routing
                answer = manual_tool_routing(query, qdrant_client, collection_name)
            
            print(f"\\n🤖 {answer}\\n")
            
            # Update chat history
            chat_history.append([query, answer])
            
        except Exception as e:
            logger.exception("❌ Query failed.")
            print(f"❌ Error: {str(e)}\\n")

# --------------------------------
# 📥 Pipeline Execution Function (unchanged)
# --------------------------------

def run_rag_pipeline(input_dataset_path, collection_name="my_dataset"):
    """Runs the ingestion pipeline directly on a JSON dataset file."""
    file_name = os.path.splitext(os.path.basename(input_dataset_path))[0]
    input_dict = {
        "raw_json_path": input_dataset_path,
        "embed_json_path": f"./temp_uploads/{file_name}_embeddings.json",
        "source_name": file_name,
        "title": "Custom Dataset",
        "collection_name": collection_name
    }

    logger.info("🔧 Running dataset ingestion → embedding → Qdrant upload...")
    result = rag_pipeline.invoke(input_dict)
    return result

# --------------------------------
# 💬 Original Chat Loop (unchanged)
# --------------------------------

def original_chat_loop(qdrant_client, collection_name):
    """Original RAG-only chat loop"""
    print("\\n💬 You can now ask questions! Type 'exit' to quit.\\n")
    messages = []

    while True:
        query = input("🧠 Ask your query: ").strip()
        if query.lower() in {"exit", "quit"}:
            print("👋 Goodbye!")
            break

        try:
            # Retrieve relevant chunks from Qdrant
            query_inputs = {
                "qdrant_client": qdrant_client,
                "collection_name": collection_name,
                "query": query,
                "history": messages
            }
            response = query_pipe.invoke(query_inputs)
            retrieved_chunks = response["contexts"]

            # Build prompt and get response
            prompt_template = build_prompt(query, retrieved_chunks)
            prompt_text = prompt_template.format()
            answer = get_groq_response(prompt_text)

            # Print outputs
            print("\\n🤖 Answer:\\n", answer)
            print("\\n📚 Contexts used:")
            for chunk in retrieved_chunks:
                print(f"- ID={chunk.get('id')}, Score={chunk.get('score', 'N/A')}, Meta={chunk.get('metadata')}")

            # Save to chat history
            chat_history.append([query, answer, retrieved_chunks])

        except Exception as e:
            logger.exception("❌ Query failed.")
            print(f"❌ Error: {str(e)}\\n")

# --------------------------------
# 🚀 Entry Point
# --------------------------------

def main():
    """Main function with choice between modes"""
    
    print("📚 Enhanced RAG + Weather Agent System")
    print("\\nChoose mode:")
    print("1. Agent Mode (RAG + Weather + Smart Routing)")
    print("2. RAG Only Mode (Original)")
    
    mode = input("\\nEnter choice (1 or 2): ").strip()
    
    dataset_path = input("📄 Enter dataset JSON path: ").strip()

    if not os.path.exists(dataset_path):
        print("❌ Dataset file not found.")
        sys.exit(1)

    try:
        # Run ingestion pipeline
        print("\\n🔄 Ingesting dataset...")
        ingest_result = run_rag_pipeline(dataset_path, collection_name="crop_dataset")
        
        if ingest_result.get("qdrant_client") is None:
            raise Exception("❌ Qdrant client not initialized.")

        print("✅ Dataset ingestion complete!")
        
        # Choose chat mode
        if mode == "1":
            # Agent mode with smart routing
            agent_chat_loop(
                qdrant_client=ingest_result["qdrant_client"],
                collection_name=ingest_result["collection_name"]
            )
        else:
            # Original RAG-only mode
            original_chat_loop(
                qdrant_client=ingest_result["qdrant_client"],
                collection_name=ingest_result["collection_name"]
            )

    except Exception as e:
        logger.exception("❌ Fatal pipeline error.")
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()