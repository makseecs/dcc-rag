import axios from "axios";

const apiUrl = axios.create({
  baseURL: process.env.REACT_APP_API_BASE_URL,
});

export const authApi = {
  login: (email, password) => {
    const formData = new URLSearchParams();
    formData.append("username", email);
    formData.append("password", password);

    return apiUrl.post("/auth/login", formData.toString(), {
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
    });
  },
  signup: (username, email, password) =>
    apiUrl.post("/auth/signup", {
      username: username,
      email: email,
      password_hash: password,
    }),
  forgotPassword: (email) => apiUrl.post("/auth/forgot-password", { email }),
};

export default authApi;
