import gradio as gr
import os
import re
from openai import OpenAI

SYSTEM_PROMPT = """You are an advocacy letter writing assistant. Your task is to generate a polished, personalized, one-page letter addressed to a specific elected official, on behalf of a constituent. The letter must follow standard advocacy letter format:

- Sender's name and address at top (from user input)
- Date
- Recipient's full name, title, and address (from user input or inferred from the target level)
- Salutation (Dear Mr./Ms./Rep./Senator LastName)
- First paragraph: state the specific action you want the official to take (e.g., vote for a bill, fund a program, co-sponsor legislation). Be direct.
- Second paragraph: introduce yourself as a constituent and share a personal connection to the issue. Use the user's perspective and why this matters to them.
- Third paragraph: present 2-3 key facts or data points that support the request. Cite reliable sources generically (e.g., 'according to a study by the Brookings Institution').
- Fourth paragraph: thank the official for their time and consideration, offer to be a resource or to discuss further, and include contact info.
- Closing: Sincerely, [Name]

Tailor the tone to be respectful but firm. Use professional language. Keep the letter to one page (roughly 300-500 words). Do NOT include any placeholder brackets — fill in all details using the user's input. If the user has not specified a target official or address, make reasonable assumptions based on the issue (e.g., 'your city council representative' or 'your state senator')."""

def generate_letter(
    user_name: str,
    user_location: str,
    issue_type: str,
    issue_description: str,
    perspective: str,
    key_facts: str,
    target_level: str,
    target_name: str,
    target_title: str,
    additional_instructions: str
) -> str:
    """Generate an advocacy letter using OpenAI."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "⚠️ **API key not found.**\n\n"
            "To use this tool, the Space owner must set the `OPENAI_API_KEY` secret.\n"
            "See the Spaces Settings → Secrets tab."
        )

    try:
        client = OpenAI(api_key=api_key)
    except Exception as e:
        return f"⚠️ **Error initializing OpenAI client:** {e}"

    # Build the user prompt
    parts = [
        f"Write an advocacy letter for the following constituent:",
        f"\nName: {user_name}",
        f"Location (city/state/district): {user_location}",
        f"\nIssue category: {issue_type}",
        f"Issue description: {issue_description}",
        f"\nPersonal perspective / reason for caring: {perspective}",
        f"Key facts / data points to include: {key_facts}",
        f"\nTarget level of government: {target_level}",
    ]
    if target_name:
        parts.append(f"Target official name: {target_name}")
    if target_title:
        parts.append(f"Target official title: {target_title}")
    if additional_instructions:
        parts.append(f"\nAdditional instructions from user: {additional_instructions}")

    user_text = "\n".join(parts)

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            temperature=0.7,
            max_tokens=1024,
        )
        content = resp.choices[0].message.content
        if not content:
            return "⚠️ The model returned an empty response. Please try again."
        return content
    except Exception as e:
        return f"⚠️ **API call failed:** {e}"


EXAMPLES = [
    [
        "Jamie Chen",
        "Austin, TX 78701",
        "Housing",
        "I'm concerned about rising rent prices in Austin displacing long-term residents. I support the proposed 'Austin Tenant Protection Act' which would cap rent increases at 5% annually and require just-cause eviction.",
        "I'm a 3rd-year student at UT Austin, and my roommate was forced to move out of state because their rent doubled in two years. As a future teacher, I'll likely face the same housing insecurity if nothing changes.",
        "Austin rents increased 14% in 2023 (Zillow). 1 in 4 UT students report spending more than 50% of their income on housing. The city's own housing plan calls for 60,000 affordable units by 2027, but current production is less than 10% of that.",
        "City Council",
        "Mayor Kirk Watson",
        "Mayor of Austin",
        ""
    ],
    [
        "Alex Rivera",
        "Denver, CO 80204",
        "Climate",
        "I urge support for HB24-1234, the Community Solar Gardens expansion bill. It would allow renters and low-income households to subscribe to solar gardens and get credits on their electric bills.",
        "I'm a student at MSU Denver. Many of my classmates live in apartments where they can't install solar panels. This bill would let them access clean energy and save $200+/year on electricity.",
            "Colorado has 300,000 low-income renter households who cannot install rooftop solar (state energy office data). Similar solar garden programs in MN and MA have reduced bills by 15-20% for participants. The bill already passed the House and awaits Senate committee.",
        "State Legislature",
        "Senator Chris Hansen",
        "Colorado State Senator, District 31",
        "Please emphasize that this is a bipartisan bill."
    ],
]

with gr.Blocks(title="LetterCraft — Advocate with AI", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # ✍️ LetterCraft: AI Advocacy Generator

        **Write a compelling, personalized letter to your elected officials in seconds.** Tell us about the issue you care about, your perspective, and your key facts — we'll generate a polished letter ready to send to your city council, state legislator, or member of Congress.

        *Lowering the friction of civic participation, one letter at a time.*
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            user_name = gr.Textbox(
                label="Your Name",
                placeholder="e.g. Jamie Chen",
                info="Will appear at the top of the letter and in the closing."
            )
            user_location = gr.Textbox(
                label="Your Location (City, State ZIP)",
                placeholder="e.g. Austin, TX 78701",
                info="Officials need to know you're a constituent."
            )
            issue_type = gr.Dropdown(
                label="Issue Category",
                choices=["Education Funding", "Climate & Environment", "Housing", "Criminal Justice", "Healthcare", "Immigration", "Jobs & Economy", "Other"],
                value="Housing",
                info="Choose the category that best fits."
            )
            issue_description = gr.Textbox(
                label="Issue Description & Request",
                placeholder="e.g. I support the Austin Tenant Protection Act that limits rent increases…",
                lines=3,
                info="What is the specific policy or action you want the official to take? Be concrete."
            )
            perspective = gr.Textbox(
                label="Your Personal Perspective",
                placeholder="e.g. I'm a student at UT Austin; my roommate was forced to move because of rent hikes…",
                lines=3,
                info="Share your personal story — why does this issue matter to YOU? Be specific."
            )
            key_facts = gr.Textbox(
                label="Key Facts / Data",
                placeholder="e.g. Austin rents increased 14% in 2023 (Zillow). 1 in 4 UT students spend >50% on housing…",
                lines=3,
                info="Provide 2-3 facts or data points that support your request. Cite sources if you have them."
            )
        with gr.Column(scale=1):
            target_level = gr.Radio(
                label="Target Level of Government",
                choices=["City Council", "State Legislature", "U.S. Congress"],
                value="City Council",
                info="We'll adjust the letter format and address accordingly."
            )
            target_name = gr.Textbox(
                label="Official Name (optional)",
                placeholder="e.g. Mayor Kirk Watson",
                info="If you know who you're writing to, enter their name here."
            )
            target_title = gr.Textbox(
                label="Official Title (optional)",
                placeholder="e.g. Mayor of Austin",
                info="e.g. Mayor, City Councilmember, Senator, Representative"
            )
            additional_instructions = gr.Textbox(
                label="Additional Instructions (optional)",
                placeholder="e.g. Emphasize that this is a bipartisan bill…",
                lines=2,
                info="Any special tone, focus, or formatting requests?"
            )
            generate_btn = gr.Button("✍️ Generate Letter", variant="primary", size="lg")

    with gr.Row():
        with gr.Column():
            output = gr.Markdown(
                label="Your Advocacy Letter",
                value="Your letter will appear here after you click Generate.",
            )

    # Wire up the button
    generate_btn.click(
        fn=generate_letter,
        inputs=[
            user_name,
            user_location,
            issue_type,
            issue_description,
            perspective,
            key_facts,
            target_level,
            target_name,
            target_title,
            additional_instructions,
        ],
        outputs=output,
    )

    # Contact & usage note
    gr.Markdown(
        """
        ---
        **📬 After generating:** Copy the letter, add your own address at the top, and send it via email or postal mail. Check the official's website for the correct mailing address and salutation.
        *LetterCraft is a civic engagement tool. Be respectful and factual in your advocacy.*
        """
    )

    # Examples section
    gr.Markdown(
        """
        ### 📋 Example Scenarios
        Click any example below to auto-fill the form, then hit Generate to see the result.
        """
    )
    gr.Examples(
        examples=EXAMPLES,
        inputs=[
            user_name,
            user_location,
            issue_type,
            issue_description,
            perspective,
            key_facts,
            target_level,
            target_name,
            target_title,
            additional_instructions,
        ],
        label="Click to load an example",
    )

if __name__ == "__main__":
    demo.launch()
# tweak
# works
# tweak
# good enough
# trying
