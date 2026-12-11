
import os
import gradio as gr

from retriever import (
    ingest_pdf,
    get_available_pdfs
)

from rag import ask_question


# ----------------------------------
# 1. Load existing namespaces
# ----------------------------------

def get_dropdown_choices():

    namespaces = get_available_pdfs()

    # Initially, namespace itself is displayed
    return [
        (namespace, namespace)
        for namespace in namespaces
    ]


initial_choices = get_dropdown_choices()

initial_value = (
    initial_choices[0][1]
    if initial_choices
    else None
)


# ----------------------------------
# 2. Process uploaded PDF
# ----------------------------------

def process_pdf(pdf_path):

    if not pdf_path:
        return (
            "Please upload a PDF first.",
            gr.update()
        )

    try:

        result = ingest_pdf(pdf_path)

        namespace = result["namespace"]
        filename = result["filename"]
        total_chunks = result["total_chunks"]

        # Refresh namespace dropdown
        choices = get_dropdown_choices()

        status = f"""
        ### PDF Successfully Processed!

        **Filename:** {filename}

        **Namespace:** `{namespace}`

        **Total chunks:** {total_chunks}

        Your PDF is now ready for question answering.
        """

        return (
            status,
            gr.update(
                choices=choices,
                value=namespace
            )
        )

    except Exception as e:

        return (
            f"Error processing PDF: {str(e)}",
            gr.update()
        )


# ----------------------------------
# 3. Chat function
# ----------------------------------

def chat(message, history, namespace):

    if not message.strip():

        return history, ""

    if not namespace:

        history = history or []

        history.append({
            "role": "user",
            "content": message
        })

        history.append({
            "role": "assistant",
            "content": "Please upload and select a PDF first."
        })

        return history, ""

    history = history or []

    try:

        # Generate answer using RAG
        answer = ask_question(
            question=message,
            namespace=namespace,
            chat_history=history
        )

    except Exception as e:

        answer = f"An error occurred: {str(e)}"

    # Add user message
    history.append({
        "role": "user",
        "content": message
    })

    # Add assistant response
    history.append({
        "role": "assistant",
        "content": answer
    })

    return history, ""


# ----------------------------------
# 4. Clear chat
# ----------------------------------

def clear_chat():

    return []


# ----------------------------------
# 5. Build Gradio UI
# ----------------------------------

with gr.Blocks(
    title="PDF Reader RAG Application"
   
) as demo:

    gr.Markdown(
        """
        # PDF Reader - RAG Application

        Upload your PDF documents and ask questions
        to get answers using Retrieval Augmented Generation.

        Each uploaded PDF is stored in a separate
        Pinecone namespace.
        """
    )

    with gr.Row():

        # ----------------------------------
        # Left panel
        # ----------------------------------

        with gr.Column(scale=1):

            gr.Markdown("## Upload Document")

            pdf_file = gr.File(
                label="Upload PDF",
                file_types=[".pdf"],
                type="filepath"
            )

            process_button = gr.Button(
                "Process PDF",
                variant="primary"
            )

            upload_status = gr.Markdown()

            gr.Markdown("## Select Document")

            pdf_dropdown = gr.Dropdown(
                choices=initial_choices,
                value=initial_value,
                label="Available PDFs",
                interactive=True
            )

            gr.Markdown(
                """
                Select the document you want to
                ask questions about.
                """
            )

        # ----------------------------------
        # Right panel
        # ----------------------------------

        with gr.Column(scale=2):

            gr.Markdown("## Chat with your PDF")

            chatbot = gr.Chatbot(
                label="PDF Assistant",
                height=450
            )

            question_box = gr.Textbox(
                placeholder="Ask something about your PDF...",
                label="Your Question",
                lines=2
            )

            with gr.Row():

                submit_button = gr.Button(
                    "Ask Question",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "Clear Chat"
                )

    # ----------------------------------
    # Button events
    # ----------------------------------

    process_button.click(
        fn=process_pdf,
        inputs=[pdf_file],
        outputs=[
            upload_status,
            pdf_dropdown
        ]
    )

    submit_button.click(
        fn=chat,
        inputs=[
            question_box,
            chatbot,
            pdf_dropdown
        ],
        outputs=[
            chatbot,
            question_box
        ]
    )

    question_box.submit(
        fn=chat,
        inputs=[
            question_box,
            chatbot,
            pdf_dropdown
        ],
        outputs=[
            chatbot,
            question_box
        ]
    )

    clear_button.click(
        fn=clear_chat,
        outputs=chatbot
    )

    # Clear previous conversation when switching PDFs
    pdf_dropdown.change(
        fn=clear_chat,
        outputs=chatbot
    )


# ----------------------------------
# 6. Launch application
# ----------------------------------

if __name__ == "__main__":

    demo.launch(
    theme=gr.themes.Soft()
)