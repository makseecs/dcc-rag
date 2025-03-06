import React, { createContext, useContext, useEffect, useState } from "react";

// Create the AuthContext
export const AuthContext = createContext();

// Create the AuthProvider component
export const AuthProvider = ({ children }) => {
    const [user, setUser] = useState(null);

    useEffect(() => {
        const token = localStorage.getItem("token");
        if (token) {
            console.log("token", token);
            setUser({ token });
        }
    }, []);

    const login = (token) => {
        localStorage.setItem("token", token); // Store the token in localStorage
        setUser({ token });
    };

    const logout = () => {
        localStorage.removeItem("token"); // Remove the token from localStorage
        setUser(null);
    };

    return (
        <AuthContext.Provider value={{ user, login, logout }}>
            {children}
        </AuthContext.Provider>
    );
};

export const useAuth = () => useContext(AuthContext);