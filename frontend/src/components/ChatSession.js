import React, { useEffect, useState } from 'react';
import { List, Button, Input, message } from 'antd';
import { api } from '../services/api';

function ChatSession({ selectedSession, setSelectedSession }) {
  const [sessions, setSessions] = useState([]);
  const [newSessionName, setNewSessionName] = useState('');

  useEffect(() => {
    fetchSessions();
  }, []);

  const fetchSessions = async () => {
    const response = await api.getSessions();
    setSessions(response.data);
  };

  const createSession = async () => {
    if (!newSessionName.trim()) return message.error("Chat name cannot be empty.");
    try {
      const response = await api.createSession(newSessionName);
      setSessions([...sessions, response.data]);
      setSelectedSession(response.data.session_id);
      setNewSessionName('');
    } catch (e) {
      message.error("Failed to create session: " + e.message);
    }
  };
  const deleteSession = async (sessionId) => {
    try {
      await api.deleteSession(sessionId);
      setSessions(sessions.filter(s => s.session_id !== sessionId));
      if (selectedSession === sessionId) setSelectedSession(null);
      message.success("Session deleted.");
    } catch (e) {
      message.error("Failed to delete session: " + e.message);
    }
  };

  return (
    <div className="chat-session">
      <Input
        placeholder="New Chat Name"
        value={newSessionName}
        onChange={(e) => setNewSessionName(e.target.value)}
        size="large"
      />
      <Button type="primary" onClick={createSession} size="large" style={{ marginTop: 8, width: '100%' }}>
        Create Chat
      </Button>
      <List
        dataSource={sessions}
        renderItem={(session) => (
          <List.Item
            actions={[
              <Button danger size="small" onClick={() => deleteSession(session.session_id)}>
                Delete
              </Button>,
            ]}
            onClick={() => setSelectedSession(session.session_id)}
            className={selectedSession === session.session_id ? 'selected' : ''}
          >
            <div>
              <strong>{session.name}</strong>
              <br />
              <small>{new Date(session.last_updated).toLocaleString()}</small>
            </div>
          </List.Item>
        )}
      />
    </div>
  );
}

export default ChatSession;