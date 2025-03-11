import axios from "axios";

const apiUrl = axios.create({
  baseURL: process.env.REACT_APP_API_BASE_URL,
});

export const api = {
  getSessions: () => apiUrl.get("/chat/sessions"),
  fetchLlmModels: (token) =>
    apiUrl.get("/fetch-llm-models", {
      headers: { Authorization: `Bearer ${token}` },
    }),
  saveLlmModel: (token, chat_id, llmModel) =>
    apiUrl.post(
      "/save-llm-model",
      { chat_id: chat_id, llm_model: llmModel },
      { headers: { Authorization: `Bearer ${token}` } }
    ),
  createSession: (name) => apiUrl.post("/chat/sessions", { name }), // Send as JSON body
  deleteSession: (sessionId) => apiUrl.delete(`/chat/sessions/${sessionId}`),
  clearHistory: (sessionId) => apiUrl.post(`/chat/sessions/${sessionId}/clear`),
  sendMessage: (sessionId, prompt) => {
    return fetch(
      `${process.env.REACT_APP_API_BASE_URL}/chat/sessions/${sessionId}/message`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ prompt }),
      }
    );
  },
  uploadDocument: (formData) =>
    apiUrl.post("/documents/upload", formData, {
      headers: { "Content-Type": "multipart/form-data" },
    }),
  getSettings: () => apiUrl.get("/settings/get-settings"),
  updateSettings: (settings) =>
    apiUrl.post("/settings/save-settings", settings),
  saveSettings: (token, settings) =>
    apiUrl.post(
      "/settings/save-settings",
      { settings },
      {
        headers: {
          Authorization: `Bearer ${token}`,
        },
      }
    ),
};

export default api;
