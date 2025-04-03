import axios from "axios";

const apiUrl = axios.create({
  baseURL: process.env.REACT_APP_API_BASE_URL || "http://localhost:8000/api",
});

export const documentApi = {
  uploadDocument: (token, formData, chat_id, documentType) => {
    formData.append("chat_id", chat_id);
    formData.append("file_type", documentType);
    return apiUrl.post("/knowledge_base/knowledge-bases/upload", formData, {
      headers: { Authorization: `Bearer ${token}` },
    });
  },
  deactivateDocument: (token, kb_id, deactivate) => {
    return apiUrl.delete("/knowledge_base/knowledge-bases/deactivate", {
      data: { deactivate, kb_id },
      headers: { Authorization: `Bearer ${token}` },
    });
  },
  fetchDocumentsForChat: (token, chatId) => {
    return apiUrl.get(`/knowledge_base/knowledge-bases/chat/${chatId}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
  },
  removeKnowledgeBaseFromChat: (token, kbId, chatId) => {
    return apiUrl.post(
      "/knowledge_base/knowledge-bases/remove-from-chat",
      null,
      {
        params: {
          user_id: token, // Ensure user_id is stored in localStorage
          kb_id: kbId,
          chat_id: chatId,
        },
        headers: { Authorization: `Bearer ${token}` },
      }
    );
  },
  previewDocument: (token, docId) => {
    return apiUrl.get(`/knowledge_base/knowledge-bases/${docId}/preview`, {
      headers: { Authorization: `Bearer ${token}` },
      responseType: 'arraybuffer'  // This is important for binary files
    });
  },
};

export default documentApi;
