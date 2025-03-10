import axios from "axios";

const apiUrl = axios.create({
  baseURL:
    process.env.REACT_APP_API_BASE_URL || "http://192.168.1.149:8001/api",
});

export const chatApi = {
  fetchChats: (token) => {
    return apiUrl.get("/chat/chats", {
      headers: { Authorization: `Bearer ${token}` },
    });
  },
  deleteChat: (token, id) => {
    return apiUrl.delete(
      `/chat/chats`,
      { data: {id}, headers: { Authorization: `Bearer ${token}` } }
    );
  },
  createChat: (token, data) => {
    return apiUrl.post("/chat/chats", data, {
      headers: { Authorization: `Bearer ${token}` },
    });
  },
  fetchChatHistory: (token, chatId) => {
    return apiUrl.get(`/chat/chats/${chatId}/history`, {
      headers: { Authorization: `Bearer ${token}` },
    });
  },
  clearChatHistory: (token, chatId) => {
    return apiUrl.delete(`/chat/clear-chat-history/${chatId}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
  },
  addMessage: (token, chatId, message) => {
    return apiUrl.post(
      `/chat/chats/${chatId}/messages`,
      message,
      { headers: { Authorization: `Bearer ${token}` } }
    );
  },
  createKnowledgeBase: (token) => {
    return apiUrl.post(
      "/chat/knowledge-bases",
      { name: "New KB", content: "Sample content" },
      { headers: { Authorization: `Bearer ${token}` } }
    );
  },
  fetchKnowledgeBases: (token) => {
    return apiUrl.get("/chat/knowledge-bases", {
      headers: { Authorization: `Bearer ${token}` },
    });
  },
};

export default chatApi;
