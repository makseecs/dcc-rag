import React, { useState } from "react";
import axios from "axios";
import authApi from "../../../services/authService";

const ForgotPassword = () => {
    const [email, setEmail] = useState("");

    const handleForgotPassword = async (e) => {
        e.preventDefault();
        try {
            await authApi.forgotPassword(email);
            alert("Password reset link sent to your email");
        } catch (error) {
            alert("Failed to send password reset link");
        }
    };

    return (
        <div className="auth-page">
            <h2>Forgot Password</h2>
            <form onSubmit={handleForgotPassword}>
                <input type="email" placeholder="Email" value={email} onChange={(e) => setEmail(e.target.value)} required />
                <button type="submit">Send Reset Link</button>
            </form>
        </div>
    );
};

export default ForgotPassword;