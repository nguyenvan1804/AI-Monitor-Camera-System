import * as React from 'react';
import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { WelcomePage } from './components/WelcomePage';
import { InferencePage } from './components/InferencePage';

const App: React.FC = () => {
  const [showLogin, setShowLogin] = useState(false);   
  const [isLoggedIn, setIsLoggedIn] = useState(false);

  return (
    <div className="w-full h-screen overflow-hidden bg-black font-sans text-slate-100">
      <AnimatePresence mode="wait">

        {!isLoggedIn && (
          <motion.div
            key="welcome"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, scale: 1.05, filter: 'blur(10px)' }}
            transition={{ duration: 0.5 }}
            className="absolute inset-0"
          >
            <WelcomePage
              showLogin={showLogin}
              onOpenLogin={() => setShowLogin(true)}    
              onCloseLogin={() => setShowLogin(false)}   
              onLoginSuccess={() => {
                setShowLogin(false);
                setIsLoggedIn(true);                   
              }}
            />
          </motion.div>
        )}

        {isLoggedIn && (
          <motion.div
            key="inference"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5 }}
            className="absolute inset-0"
          >
            <InferencePage 
              onLogout={() => setIsLoggedIn(false)}
            />
          </motion.div>
        )}

      </AnimatePresence>
    </div>
  );
};

export default App;
