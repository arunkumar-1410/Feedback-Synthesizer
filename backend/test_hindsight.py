
import os
from dotenv import load_dotenv
from hindsight_client import Hindsight

load_dotenv()

client = Hindsight(
    base_url=os.getenv("HINDSIGHT_API_URL"),
    api_key=os.getenv("HINDSIGHT_API_KEY")
)

bank_id = os.getenv("HINDSIGHT_BANK_ID")

try:
    print("Connecting to Hindsight...")

    print("\nRetrieving saved customer feedback...")

    result = client.recall(
        bank_id=bank_id,
        query="What problem did the customer report about checkout?"
    )

    print("\nRetrieved memories:")

    for memory in result.results:
        print("-", memory.text)

    print("\nMemory retrieval successful!")

except Exception as error:
    print("\nHindsight error:", error)

finally:
    client.close()
    print("\nHindsight connection closed.")
