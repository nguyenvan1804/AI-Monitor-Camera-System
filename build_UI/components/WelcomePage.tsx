import * as React from "react";
import { motion } from "framer-motion";
import { Shield, Heart, Activity, AlertTriangle, ScanEye } from "lucide-react";
import Login from "./LoginPage";

interface WelcomePageProps {
  showLogin: boolean;
  onOpenLogin: () => void;
  onCloseLogin: () => void;
  onLoginSuccess: () => void;
}

const FloatingIcon = ({
  icon,
  delay,
  x,
  y,
}: {
  icon: React.ReactNode;
  delay: number;
  x: number;
  y: number;
}) => (
  <motion.div
    className="absolute text-black/10 pointer-events-none"
    initial={{ opacity: 0, x, y }}
    animate={{
      opacity: [0.1, 0.2, 0.1],
      y: [y, y - 40, y],
      x: [x, x + 20, x],
      rotate: [0, 10, -10, 0],
    }}
    transition={{
      duration: 10 + Math.random() * 5,
      repeat: Infinity,
      delay,
      ease: "easeInOut",
    }}
  >
    <div className="scale-[0.75]">{icon}</div>
  </motion.div>
);

export const WelcomePage: React.FC<WelcomePageProps> = ({
  showLogin,
  onOpenLogin,
  onCloseLogin,
  onLoginSuccess,
}) => {
  return (
    <div className="relative w-full min-h-screen bg-[#f0f6ff] overflow-hidden p-4 flex flex-col items-center">
      {/* === TOP NAVBAR === */}
      <nav className="w-full fixed top-0 left-0 z-50 bg-white/80 backdrop-blur-md shadow-sm px-6 py-3 flex items-center justify-between border-b border-gray-200">
        <div className="flex items-center gap-3">
          <ScanEye size={40} className="text-teal-500" />
        </div>

        <div className="flex items-center gap-4">
          <button
            onClick={onOpenLogin}
            className="px-6 py-2 rounded-full font-medium
               w-28 text-center
               bg-teal-500 text-white 
               hover:bg-teal-600 transition"
          >
            Login
          </button>
        </div>
      </nav>

      {/* Noise background */}
      <div className="absolute inset-0 bg-[url('https://grainy-gradients.vercel.app/noise.svg')] opacity-20 mix-blend-overlay pointer-events-none"></div>

      <div className="relative z-10 max-w-6xl w-full flex flex-col items-center">
        {/* ==== HERO SECTION FULL BACKGROUND ==== */}
        <section
          className="relative w-screen h-screen flex items-center"
          style={{
            backgroundImage: "url('/image/backgroundImage.png')",
            backgroundSize: "cover",
            backgroundPosition: "center",
            backgroundRepeat: "no-repeat",
          }}
        >
          {/* Text + Logo */}
          <div className="relative z-10 max-w-3xl px-10 md:px-20 ml-10">
            <div className="relative mb-2"></div>
            <h1 className="text-5xl font-bold text-teal-400">Welcome to</h1>
            <h1 className="text-6xl font-bold text-teal-500">Guardian Eye</h1>

            <p
              className="text-xl text-gray-700 max-w-xl mt-4"
              style={{ fontFamily: "Playfair Display, serif" }}
            >
              Make your home the safest place. 
              Guardian Eye is an AI camera system that helps detect fall hazards and unexpected accidents early.
              The safety of your loved ones is our priority.
            </p>
          </div>
        </section>

        <section className="w-full mb-20">
          <h1 className="text-5xl font-bold text-center text-gray-800 mb-20">
             Key Features
          </h1>

          <div className="flex flex-col md:flex-row items-center justify-between w-full mb-16 gap-12">
            <motion.img
              src="/image/brown-attributes1.png"
              className="w-[90%] md:w-[45%] rounded-2xl"
              initial={{ opacity: 0, x: -120 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.8, ease: "easeOut" }}
            />

            <motion.div
              className="w-full md:w-[45%]"
              initial={{ opacity: 0, x: 120 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.8, ease: "easeOut" }}
            >
              <h2 className="text-4xl font-bold text-gray-800 mb-4">
                24/7 Monitoring
              </h2>
              <p
                className="text-gray-600 text-lg leading-relaxed"
                style={{ fontFamily: "Playfair Display, serif" }}
              >
                The system operates continuously, monitoring every movement precisely to keep you at ease day or night.
              </p>
            </motion.div>
          </div>

          <div className="flex flex-col md:flex-row-reverse items-center justify-between w-full mb-16 gap-12">
            <motion.img
              src="/image/blue-attributes3.png"
              className="w-[90%] md:w-[45%] rounded-2xl"
              initial={{ opacity: 0, x: 120 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.8, ease: "easeOut" }}
            />

            <motion.div
              className="w-full md:w-[45%]"
              initial={{ opacity: 0, x: -120 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.8, ease: "easeOut" }}
            >
              <h2 className="text-4xl font-bold text-gray-800 mb-4">
                Instant Alerts
              </h2>
              <p
                className="text-gray-600 text-lg leading-relaxed"
                style={{ fontFamily: "Playfair Display, serif" }}
              >
                Send emergency notifications to your phone immediately when a fall is detected, ensuring the fastest possible response.
              </p>
            </motion.div>
          </div>

          <div className="flex flex-col md:flex-row items-center justify-between w-full mb-10 gap-12">
            <motion.img
              src="/image/red-attributes2.png"
              className="w-[90%] md:w-[45%] rounded-2xl"
              initial={{ opacity: 0, x: -120 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.8, ease: "easeOut" }}
            />

            <motion.div
              className="w-full md:w-[45%]"
              initial={{ opacity: 0, x: 120 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }}
              transition={{ duration: 0.8, ease: "easeOut" }}
            >
              <h2 className="text-4xl font-bold text-gray-800 mb-4">
                Safety & Privacy
              </h2>
              <p
                className="text-gray-600 text-lg leading-relaxed"
                style={{ fontFamily: "Playfair Display, serif" }}
              >
                Committed to protecting personal data and respecting absolute privacy, providing trust for families.
              </p>
            </motion.div>
          </div>
        </section>

        {/* Popup Login */}
        {showLogin && (
          <Login onClose={onCloseLogin} onLoginSuccess={onLoginSuccess} />
        )}
      </div>
    </div>
  );
};
