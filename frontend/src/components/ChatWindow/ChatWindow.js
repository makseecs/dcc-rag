import React, { useEffect, useState, useRef } from 'react';
import { List, Input, Button, message, Typography, Spin } from 'antd';
import { api } from '../../services/api';
import './ChatWindow.css'; // New CSS file for custom styles
import MarkdownViewer from '../../shared/components/markdown/MarkdownViewer';

const { Text, Paragraph } = Typography;

function ChatWindow({ sessionId }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false); // Track loading state for "Bot is thinking"

  useEffect(() => {
    fetchMessages();
  }, [sessionId]);

  const fetchMessages = async () => {
    try {
      const session = (await api.getSessions()).data.find(s => s.session_id === sessionId);
      setMessages(session ? session.messages || [] : []);
    } catch (e) {
      message.error("Failed to fetch messages: " + e.message);
    }
  };

  const sendMessage = async () => {
    if (!input.trim()) return;
    try {
      // Add user message immediately
      const userMessage = { role: 'user', content: input, timestamp: new Date() };
      setMessages([...messages, userMessage]);
      setInput(''); // Clear input
      setIsLoading(true); // Show "Bot is thinking"
      
      // Add "Bot is thinking" message temporarily
      setMessages(prev => [...prev, { role: 'assistant', content: 'Bot is thinking', timestamp: new Date() }]);

      // Send message to server and get full response
      const response = await fetch(`http://192.168.1.149:8000/api/chat/sessions/${sessionId}/message`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ prompt: input }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      const botResponse = data.answer;

      // Remove "Bot is thinking" and add the full LLM response
      setMessages(prev => prev.filter(msg => msg.content !== 'Bot is thinking').concat({
        role: 'assistant',
        content: botResponse,
        timestamp: new Date(),
      }));
      setIsLoading(false); // Hide loading state
    } catch (e) {
      message.error("Failed to send message: " + e.message);
      setIsLoading(false); // Hide loading state on error
      // Optionally, keep or remove "Bot is thinking" on error
      setMessages(prev => prev.filter(msg => msg.content !== 'Bot is thinking'));
    }
  };

  const clearHistory = async () => {
    try {
      await api.clearHistory(sessionId);
      setMessages([]);
      message.success("Chat history cleared.");
    } catch (e) {
      message.error("Failed to clear history: " + e.message);
    }
  };

  // Custom Markdown parsing and formatting for the response
  const formatMessage = (content) => {
    console.log('Debug: Formatting content:', content); // Debug log to check input
    // Split content into paragraphs (double newlines) and handle lists and bold text
    const paragraphs = content.split('\n\n').map((para, index) => {
      const lines = para.split('\n').map(line => line.trim()).filter(line => line);
      if (!lines.length) return null;

      return (
        <Paragraph key={index} style={{ margin: 0, fontSize: '14px' }}> {/* Reduced font size for compactness */}
          {lines.map((line, lineIndex) => {
            if (/^\d+\.\s/.test(line)) {
              // Handle numbered lists (e.g., "1. Icons logic for notification list: In Progress - Description: List notification icons for every action")
              const cleaned = line.replace(/^\d+\.\s*/, '').trim();
              const [task, rest] = cleaned.split(' - ');
              const [taskName, status] = task.split(': ');
              const description = rest?.replace('Description: ', '') || '';
              return (
                <div key={lineIndex} className="list-item">
                  {line.match(/^\d+\./)[0]} {taskName}: {status} {description && `- Description: ${description}`}
                </div>
              );
            } else if (line.startsWith('**') && line.endsWith('**')) {
              // Handle bold text (e.g., "**Tasks In Progress:**")
              return <Text strong key={lineIndex}>{line.replace(/\*\*/g, '')}</Text>;
            } else {
              // Handle regular text (paragraphs)
              return <span key={lineIndex}>{line}<br /></span>;
            }
          })}
        </Paragraph>
      );
    }).filter(p => p !== null);

    return paragraphs;
  };

  // Handle Enter key press to send message
  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  return (
    <div className="chat-window">
      <List className="chat-messages" dataSource={messages} renderItem={(msg) => (
        <List.Item className={msg.role === 'user' ? 'user-message' : 'assistant-message'}>
          {/* <Text strong className="message-label">{msg.role === 'user' ? 'You' : 'Bot'}:</Text> */}
          <div className={msg.role === 'assistant' ? 'bot-text' : 'user-text'}>
            {msg.content === 'Bot is thinking' ? (
              <Spin size="small" /> // Show spinner for "Bot is thinking"
            ) : (
              <MarkdownViewer markdownContent={msg.content} />
            )}
          </div>
          {msg.timestamp && msg.content !== 'Bot is thinking' && (
            console.log('Debug: Timestamp:', msg.timestamp), // Debug log to check timestamp
            <div className="timestamp"><small>{new Date(msg.timestamp).toLocaleTimeString()}</small></div>
          )}
        </List.Item>
      )} />
      <div className="chat-input">
        <Input.TextArea 
          value={input} 
          onChange={(e) => setInput(e.target.value)} 
          onKeyPress={handleKeyPress} // Handle Enter key
          rows={3} // Reduced rows for compactness
          placeholder="Type your message..."
          size="large"
          className="chat-input-area"
          disabled={isLoading} // Disable input while loading
        />
        <div className="chat-actions">
          <Button 
            type="primary" 
            onClick={sendMessage} 
            size="middle" // Reduced size for compactness
            className="send-button"
            disabled={isLoading} // Disable button while loading
          >
            Send
          </Button>
          <Button 
            onClick={clearHistory} 
            size="middle" // Reduced size for compactness
            danger 
            className="clear-button"
            disabled={isLoading} // Disable button while loading
          >
            Clear History
          </Button>
        </div>
      </div>
    </div>
  );
}

export default ChatWindow;