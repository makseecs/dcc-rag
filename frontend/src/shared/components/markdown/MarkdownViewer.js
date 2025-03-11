import React from "react";
import "./MarkdownViewer.css";

// Helper function to parse Markdown content
const parseMarkdown = (text) => {
  // Split the text into lines
  return text?.split("\n").map((line, index) => {
    // Parse bold text (e.g., **bold**)
    let boldRegex = /\*\*(.*?)\*\*/g;
    line = line.replace(boldRegex, "<strong>$1</strong>");

    // Parse italic text (e.g., *italic* or _italic_)
    let italicRegex = /(\*|_)(.*?)\1/g;
    line = line.replace(italicRegex, "<em>$2</em>");

    // Parse headings (e.g., #, ##, ###)
    if (line.startsWith("### ")) {
      return `<h3 key="${index}" dir="auto">${line.replace("### ", "")}</h3>`;
    }
    if (line.startsWith("## ")) {
      return `<h2 key="${index}" dir="auto">${line.replace("## ", "")}</h2>`;
    }
    if (line.startsWith("# ")) {
      return `<h1 key="${index}" dir="auto">${line.replace("# ", "")}</h1>`;
    }

    // Parse unordered lists (e.g., - or *)
    if (line.startsWith("- ") || line.startsWith("* ")) {
      return `<li key="${index}" dir="auto">${line.slice(2)}</li>`;
    }

    // Parse paragraphs
    if (line.trim() === "") {
      return `<br key="${index}" />`; // Handle empty lines as line breaks
    }

    // Return parsed paragraph with HTML support
    return `<p key="${index}" dir="auto">${line}</p>`;
  }).join(""); // Join the array into a single HTML string
};

// Main Markdown Viewer Component
const MarkdownViewer = ({ content }) => {
  // Check if the content is already in HTML format
  const isHtmlContent = /<[a-z][\s\S]*>/i.test(content);
  
  return (
    <div className="markdown-container">
      {isHtmlContent ? (
        // Render as HTML if the content contains HTML tags
        <div dangerouslySetInnerHTML={{ __html: content }} />
      ) : (
        // Otherwise, parse and render as Markdown
        <div dangerouslySetInnerHTML={{ __html: parseMarkdown(content) }} />
      )}
    </div>
  );
};

export default MarkdownViewer;