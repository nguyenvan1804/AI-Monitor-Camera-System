import { MdAlternateEmail } from "react-icons/md";
import { FaFingerprint, FaRegEye, FaRegEyeSlash } from "react-icons/fa";
import { useState } from "react";
import { motion } from "framer-motion";
import { ScanEye } from "lucide-react";

interface LoginProps {
  onClose: () => void;
  onLoginSuccess: () => void;
}

const Login = ({ onClose, onLoginSuccess }: LoginProps) => {
  const [showPassword, setShowPassword] = useState(false);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [errorMsg, setErrorMsg] = useState("");

  const togglePasswordView = () => setShowPassword(!showPassword);

  const handleLogin = () => {
    if (username === "admin" && password === "admin123") {
      setErrorMsg("");
      onLoginSuccess();
      onClose();
    } else {
      setErrorMsg("Invalid username or password");
    }
  };

  return (
    <div className="fixed inset-0 bg-black/40 backdrop-blur-md flex items-center justify-center z-50">

      {/* Modal */}
      <div className="bg-white rounded-2xl shadow-xl p-8 w-[90%] max-w-md relative animate-[fadeIn_0.2s_ease]">

        {/* Close button */}
        <button
          className="absolute right-4 top-4 text-gray-500 hover:text-black"
          onClick={onClose}
        >
          ✕
        </button>

        {/* Icon */}
        <motion.div
          animate={{
            boxShadow: [
              "0 0 0px rgba(45,212,191,0)",
              "0 0 30px rgba(45,212,191,0.3)",
              "0 0 0px rgba(45,212,191,0)",
            ],
          }}
          // transition={{ duration: 2, repeat: Infinity }}
          className="rounded-full mb-4 flex justify-center"
        >
          <ScanEye
            size={80}
            className="text-teal-500 drop-shadow-[0_0_15px_rgba(45,212,191,0.5)]"
          />
        </motion.div>

        <h1 className="text-xl font-semibold text-center text-black">
          Welcome to Guardian Eye
        </h1>

        {/* Form */}
        <div className="w-full flex flex-col gap-3 mt-4">

          {/* Username */}
          <div className="w-full flex items-center gap-2 bg-gray-100 p-3 rounded-xl">
            <MdAlternateEmail className="text-gray-700" />
            <input
              type="text"
              placeholder="Username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="bg-transparent border-0 w-full outline-none text-gray-900"
            />
          </div>

          {/* Password */}
          <div className="w-full flex items-center gap-2 bg-gray-100 p-3 rounded-xl relative">
            <FaFingerprint className="text-gray-700" />
            <input
              type={showPassword ? "text" : "password"}
              placeholder="Password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="bg-transparent border-0 w-full outline-none text-gray-900"
            />

            {showPassword ? (
              <FaRegEyeSlash
                className="absolute right-3 cursor-pointer text-gray-600"
                onClick={togglePasswordView}
              />
            ) : (
              <FaRegEye
                className="absolute right-3 cursor-pointer text-gray-600"
                onClick={togglePasswordView}
              />
            )}
          </div>
        </div>

        {errorMsg && (
          <p className="text-red-500 text-sm mt-2 text-center">{errorMsg}</p>
        )}

        <button
          onClick={handleLogin}
          className="w-full p-3 bg-black rounded-xl mt-4 hover:bg-gray-900 text-white font-semibold transition"
        >
          Login
        </button>
      </div>
    </div>
  );
};

export default Login;
