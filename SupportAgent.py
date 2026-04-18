import asyncio
import json
from openai import OpenAI

# Your OpenRouter API Key (pre-filled, no extra .env file needed)
API_KEY = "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"

# Initialize OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

# ========== 1. Prompt Chaining ==========
async def prompt_chaining(user_msg):
    print("\n====== 1. Prompt Chaining Module ======")
    print("Original user message: ", user_msg)

    # Step 1: Clean & refine user message
    res1 = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":"Refine and smooth this sentence: "+user_msg}]
    )
    clean_msg = res1.choices[0].message.content
    print("Cleaned message: ", clean_msg)

    # Step 2: Ticket type classification
    res2 = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":"Classify this support ticket into ONLY ONE category: Technical Issue / Billing Problem / User Complaint / General Inquiry. Answer briefly: "+clean_msg}]
    )
    ticket_type = res2.choices[0].message.content
    print("Classified ticket type: ", ticket_type)

    # Step 3: Generate initial reply draft
    res3 = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":"Generate a customer service reply draft for this user inquiry: "+clean_msg}]
    )
    reply_draft = res3.choices[0].message.content
    print("Initial reply draft: \n", reply_draft)
    return clean_msg, ticket_type, reply_draft


# ========== 2. Routing Dynamic Branching ==========
async def routing(ticket_type, clean_msg):
    print("\n====== 2. Routing Dynamic Routing Module ======")
    print("Current ticket route: ", ticket_type)

    # 4 exclusive business route prompts
    if "Billing" in ticket_type:
        prompt = "User has payment & refund issues. Provide official after-sales refund guidance: "+clean_msg
    elif "Complaint" in ticket_type:
        prompt = "User submitted a complaint. First empathize and comfort the user, then provide follow-up solution: "+clean_msg
    elif "Technical" in ticket_type:
        prompt = "User has software malfunction. Provide step-by-step troubleshooting guide: "+clean_msg
    else:
        prompt = "Answer the user's general question concisely and accurately: "+clean_msg

    route_result = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":prompt}]
    )
    print("Route-specific reply: \n", route_result)


# ========== 3. Parallelization Concurrent Processing ==========
# Parallel Task 1: User sentiment analysis
async def sentiment_analysis(msg):
    res = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":"Only reply with Positive / Negative / Neutral. Analyze the sentiment of this message: "+msg}]
    )
    return res.choices[0].message.content

# Parallel Task 2: Key entity information extraction
async def entity_extraction(msg):
    res = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":"Extract all product, order, account entities mentioned in the message: "+msg}]
    )
    return res.choices[0].message.content

async def parallel_process(clean_msg):
    print("\n====== 3. Parallelization Concurrent Processing Module ======")
    # Run two tasks in parallel with asyncio.gather
    sentiment_result, entity_result = await asyncio.gather(
        sentiment_analysis(clean_msg),
        entity_extract(clean_msg)
    )
    print("User message sentiment: ", sentiment_result)
    print("Extracted key entities: ", entity_result)


# ========== 4. Reflection Self-Refinement Iteration ==========
async def reflection_loop(draft):
    print("\n====== 4. Reflection Self-Refinement Module ======")

    # Round 1: Self-evaluation & feedback
    eval_res = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":"Rate this customer service reply from 1-5 on tone appropriateness, content completeness, information accuracy. List detailed improvement suggestions: "+draft}]
    )
    print("Self-evaluation & improvement suggestions: \n", eval_res.choices[0].message.content)

    # Round 2: Iterate & optimize the reply
    optimize_res = client.chat.completions.create(
        model="qwen/qwen-2.5-7b-instruct",
        messages=[{"role":"user","content":"Optimize the original reply fully based on the evaluation suggestions below. Keep all core information: \nSuggestions: "+eval_res.choices[0].message.content+"\nOriginal draft: "+draft}]
    )
    print("\nOptimized final reply: \n", optimize_res.choices[0].message.content)


# ========== Main Program Entry ==========
async def main():
    print("="*60)
    print("        AI Customer Support Ticket System | 4 Core LLM Patterns")
    print("="*60)
    user_input = input("\nPlease enter user message: ")

    # Run all 4 required modules in complete sequence
    clean_msg, ticket_type, draft = await prompt_chaining(user_input)
    await routing(ticket_type, clean_msg)
    await parallel_process(clean_msg)
    await reflection_loop(draft)

    print("\n✅ All 4 LLM design patterns completed successfully!")

if __name__ == "__main__":
    asyncio.run(main())