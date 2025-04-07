import axios from "axios";

const apiUrl = axios.create({
  baseURL: process.env.REACT_APP_API_BASE_URL || "http://localhost:8000/api",
});
apiUrl.interceptors.response.use(
  (response) => response, 
  (error) => {
    if (error.response && error.response.status === 401) {
      localStorage.removeItem("token"); 
      setUser(null);
      window.location.href = "/login"; 
    }
    return Promise.reject(error);
  }
);

export default apiUrl;