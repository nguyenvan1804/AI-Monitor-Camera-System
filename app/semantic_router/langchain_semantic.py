import os
import google.generativeai as genai
import numpy as np
import faiss
from typing import List


class Route:
    def __init__(self, name: str, utterances: List[str]):
        self.name = name
        self.utterances = utterances


class SemanticRouter:
    def __init__(self, api_key: str):
        """Khởi tạo semantic router với sẵn 2 route inside/outside."""
        genai.configure(api_key=api_key)

        self.question_routes = [
            Route(
                name="inside_data",
                utterances=[
                    "Did the person in the video fall?",
                    "Was they lying down?",
                    "Did they tumble?",
                    "When did they fall?",
                    "Describe the posture of the person in the video?",
                    "Did this person fall at around 10:30?",
                ],
            ),
            Route(
                name="outside_data",
                utterances=[
                    "Which hospital should I contact?",
                    "What should I do if the person in the video falls seriously?",
                    "Give me advice on how to handle the accident",
                    "Analyze the dangerous situation",
                    "Who should I call when an accident happens?",
                    "If the patient is unconscious, what should the camera monitor do?",
                    "Thank you."
                ],
            ),
        ]
        self.summary_routes = [
            Route(
                name="falling",
                utterances=[
                    "has fallen",
                    "fell to the ground",
                    "is lying on the floor",
                    "lying and not moving",
                    "appears to have fallen down",
                    "is on the ground",
                    "collapsed on the floor",
                    "is lying flat on the ground",
                    "a fallen person is detected",
                    "be falling or has fallen onto the floor."
                ],
            ),
            Route(
                name="normal",
                utterances=[
                    "a person is standing",
                    "a person is walking",
                    "no abnormal behavior detected",
                ],
            ),
        ]

        self._build_question_index()
        self._build_summary_index()
    
    def _build_question_index(self):
        self.q_texts = []
        self.q_map = {}

        for r in self.question_routes:
            for u in r.utterances:
                self.q_texts.append(u)
                self.q_map[u] = r

        emb = np.array([self._embed(t) for t in self.q_texts]).astype("float32")
        self.q_index = faiss.IndexFlatL2(emb.shape[1])
        self.q_index.add(emb)

    def _build_summary_index(self):
        self.s_texts = []
        self.s_map = {}

        for r in self.summary_routes:
            for u in r.utterances:
                self.s_texts.append(u)
                self.s_map[u] = r

        emb = np.array([self._embed(t) for t in self.s_texts]).astype("float32")
        self.s_index = faiss.IndexFlatL2(emb.shape[1])
        self.s_index.add(emb)

    def _embed(self, text: str) -> List[float]:
        res = genai.embed_content(model="text-embedding-004", content=text)
        return res["embedding"]
    
    def route_question(self, question: str) -> str:
        q_emb = np.array([self._embed(question)]).astype("float32")
        _, I = self.q_index.search(q_emb, 1)
        return self.q_map[self.q_texts[I[0][0]]].name


    def route_summary(self, summary: str) -> str:
        s_emb = np.array([self._embed(summary)]).astype("float32")
        _, I = self.s_index.search(s_emb, 1)
        return self.s_map[self.s_texts[I[0][0]]].name

