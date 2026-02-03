import React, { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Bot, User, Loader2, MessageCircle, X } from "lucide-react";

const ChatbotRAG: React.FC = () => {
  const [messages, setMessages] = useState<{ role: string; text: string }[]>(
    []
  );
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [isOpen, setIsOpen] = useState(false);
  const [hasOpened, setHasOpened] = useState(false);

  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = async () => {
    if (!input.trim()) return;

    const userMessage = { role: "user", text: input };
    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch("/api/v1/video/RAG_chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: input }),
      });

      const data = await res.json();

      const botMessage = {
        role: "bot",
        text: data.answer ?? "No response!",
      };

      setMessages((prev) => [...prev, botMessage]);
    } catch (error) {
      setMessages((prev) => [
        ...prev,
        { role: "bot", text: "❌ Error connecting to server." },
      ]);
    }

    setLoading(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") sendMessage();
  };

  return (
    <div className="fixed bottom-6 right-6 z-50 pointer-events-none">
      {/* Bubble Button — luôn cố định, không bị layout ảnh hưởng */}
      {!isOpen && (
        <motion.button
          onClick={() => {
            setIsOpen(true);

            if (!hasOpened) {
              setMessages((prev) => [
                ...prev,
                {
                  role: "bot",
                  text: "👋 Hello! I'm a Guardian Eye assistant. How can I help you?",
                },
              ]);
              setHasOpened(true);
            }
          }}
          initial={{ scale: 0 }}
          animate={{ scale: 1 }}
          className="w-16 h-16 rounded-full bg-teal-500 shadow-xl flex items-center justify-center hover:bg-teal-600 transition pointer-events-auto"
        >
          <MessageCircle size={32} className="text-white" />
        </motion.button>
      )}

      {/* Chat Window Wrapper — absolute, không làm thay đổi bố cục */}
      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, scale: 0.7, y: 50 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.7, y: 50 }}
            transition={{ type: "spring", stiffness: 180, damping: 15 }}
            className="absolute bottom-0 right-0 w-[350px] h-[500px] bg-slate-900/90 backdrop-blur-md border border-slate-700 rounded-2xl shadow-2xl p-4 flex flex-col pointer-events-auto"
          >
            {/* Header */}
            <div className="flex justify-between items-center mb-3 border-b border-slate-700 pb-2">
              <h2 className="text-xl font-semibold text-teal-300">
                Guardian Eye Chatbot
              </h2>
              <button
                onClick={() => setIsOpen(false)}
                className="p-1 rounded-lg hover:bg-slate-700"
              >
                <X size={20} className="text-white" />
              </button>
            </div>

            {/* Chat Area */}
            <div className="flex-1 overflow-y-auto pr-2 space-y-3">
              {messages.map((msg, index) => (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  className={`flex items-start gap-3 ${
                    msg.role === "user" ? "justify-end" : "justify-start"
                  }`}
                >
                  {msg.role === "bot" && (
                    <Bot className="text-teal-300" size={24} />
                  )}

                  <div
                    className={`max-w-[70%] px-4 py-2 rounded-xl text-sm ${
                      msg.role === "user"
                        ? "bg-teal-600 text-white rounded-br-none"
                        : "bg-slate-700 text-teal-200 rounded-bl-none"
                    }`}
                  >
                    {msg.text}
                  </div>

                  {msg.role === "user" && (
                    <User className="text-white/80" size={24} />
                  )}
                </motion.div>
              ))}

              {loading && (
                <div className="flex items-center gap-2 text-teal-300">
                  <Loader2 className="animate-spin" size={18} />
                  <span>Processing...</span>
                </div>
              )}

              <div ref={chatEndRef} />
            </div>

            {/* Input */}
            <div className="mt-3 flex gap-2">
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Enter your question..."
                className="flex-1 px-4 py-2 bg-slate-800 text-white border border-slate-600 rounded-lg focus:ring-2 focus:ring-teal-400 outline-none"
              />

              <button
                onClick={sendMessage}
                className="px-4 py-2 bg-teal-500 hover:bg-teal-600 text-white font-semibold rounded-lg transition"
              >
                Send
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default ChatbotRAG;
