def summary_serial(doc) -> dict:
    return {
        "id": str(doc["_id"]),
        "idVideo": doc.get("idVideo"),
        "timestamp": doc.get("timestamp"),
        "summary": doc.get("summary"),
        "image_base64": doc.get("image_base64")
    }


def summaries_serial(docs) -> list:
    return [summary_serial(doc) for doc in docs]
