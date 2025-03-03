import axios from 'axios';

const apiUrl = axios.create({
  baseURL: 'http://192.168.1.149:8000/api',
});

export const api = {
  getSessions: () => apiUrl.get('/chat/sessions'),
  createSession: (name) => apiUrl.post('/chat/sessions', { name }), // Send as JSON body
  deleteSession: (sessionId) => apiUrl.delete(`/chat/sessions/${sessionId}`),
  clearHistory: (sessionId) => apiUrl.post(`/chat/sessions/${sessionId}/clear`),
  sendMessage: (sessionId, prompt) => {
    return fetch(`http://192.168.1.149:8000/api/chat/sessions/${sessionId}/message`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ prompt }),
    });
  },  uploadDocument: (formData) => apiUrl.post('/documents/upload', formData, { headers: { 'Content-Type': 'multipart/form-data' } }),
  getSettings: () => apiUrl.get('/settings/get-settings'),
  updateSettings: (settings) => apiUrl.patch('/settings/update-settings', settings),
};

export default api;