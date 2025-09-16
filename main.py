# GitHub Repository Multi-Agent Analysis System
# Requirements: pip install langchain openai faiss-cpu gitpython chromadb youtube-search-python googlesearch-python tiktoken

import os
import json
import shutil
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from abc import ABC, abstractmethod
import hashlib
from pathlib import Path

# External imports
import git
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from youtube_search import YoutubeSearch
from googlesearch import search
import tiktoken

# ============================================================================
# BASE CLASSES AND DATA STRUCTURES
# ============================================================================

@dataclass
class RepoInfo:
    """Data class to store repository information"""
    url: str
    name: str
    local_path: str
    file_summaries: Dict[str, str]
    overall_summary: str
    vector_store_path: Optional[str] = None

@dataclass
class FeatureSuggestion:
    """Data class for feature suggestions"""
    feature: str
    description: str
    priority: str
    resources: List[Dict[str, str]]

class BaseTool(ABC):
    """Abstract base class for all tools"""
    
    @abstractmethod
    def run(self, *args, **kwargs):
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass
    
    @property
    @abstractmethod
    def description(self) -> str:
        pass

# ============================================================================
# AGENT 1: REPO ANALYZER AGENT - TOOLS
# ============================================================================

class CloneRepoTool(BaseTool):
    """Tool to clone GitHub repositories"""
    
    name = "clone_repo"
    description = "Clone a GitHub repository to local storage"
    
    def __init__(self, base_path: str = "./repos"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(exist_ok=True)
    
    def run(self, repo_url: str) -> Dict[str, Any]:
        """Clone repository and return local path"""
        # Extract repo name from URL
        repo_name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
        repo_hash = hashlib.md5(repo_url.encode()).hexdigest()[:8]
        
        # Try up to 3 different paths if needed
        for attempt in range(3):
            try:
                # Use a different directory name for each attempt
                suffix = f"_{attempt}" if attempt > 0 else ""
                local_path = self.base_path / f"{repo_name}_{repo_hash}{suffix}"
                
                # Safely remove directory if it exists
                if local_path.exists():
                    try:
                        shutil.rmtree(local_path, ignore_errors=True)
                        # Wait a moment for Windows to release file handles
                        import time
                        time.sleep(1)
                    except Exception as e:
                        print(f"Warning: Could not remove existing directory: {e}")
                
                # Make sure parent directory exists and is writable
                self.base_path.mkdir(exist_ok=True)
                
                print(f"Cloning {repo_url} to {local_path} (attempt {attempt+1}/3)")
                
                # Try using git command directly if gitpython fails
                try:
                    git.Repo.clone_from(repo_url, local_path, depth=1)
                except Exception as git_err:
                    # If first method fails, try using os.system as fallback
                    import subprocess
                    print(f"GitPython failed: {git_err}, trying subprocess...")
                    result = subprocess.run(
                        ["git", "clone", "--depth=1", repo_url, str(local_path)],
                        capture_output=True,
                        text=True
                    )
                    
                    if result.returncode != 0:
                        raise Exception(f"Git clone failed: {result.stderr}")
                
                # Verify clone was successful by checking for .git directory
                if not (local_path / ".git").exists():
                    raise Exception("Clone appeared to succeed but .git directory not found")
                    
                return {
                    "success": True,
                    "local_path": str(local_path),
                    "repo_name": repo_name
                }
                
            except Exception as e:
                print(f"Clone attempt {attempt+1} failed: {e}")
                # Sleep between retries
                import time
                time.sleep(2)
        
        # All attempts failed
        return {
            "success": False,
            "error": f"Failed to clone repo after multiple attempts. Try running as administrator or check folder permissions."
        }

class ParseFilesTool(BaseTool):
    """Tool to parse repository files"""
    
    name = "parse_files"
    description = "Parse and extract code files from repository"
    
    # File extensions to process
    CODE_EXTENSIONS = {
        '.py', '.js', '.jsx', '.ts', '.tsx', '.java', '.cpp', '.c', '.h',
        '.cs', '.go', '.rs', '.php', '.rb', '.swift', '.kt', '.scala',
        '.md', '.txt', '.json', '.yaml', '.yml', '.toml', '.ini'
    }
    
    def run(self, repo_path: str) -> Dict[str, str]:
        """Parse files and return their contents"""
        files_content = {}
        repo_path = Path(repo_path)
        
        for file_path in repo_path.rglob('*'):
            if file_path.is_file() and file_path.suffix in self.CODE_EXTENSIONS:
                # Skip hidden files and common ignore patterns
                if any(part.startswith('.') for part in file_path.parts):
                    continue
                if any(ignore in str(file_path) for ignore in ['node_modules', '__pycache__', 'dist', 'build']):
                    continue
                
                try:
                    relative_path = file_path.relative_to(repo_path)
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        # Limit file size to prevent memory issues
                        if len(content) < 100000:  # ~100KB
                            files_content[str(relative_path)] = content
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")
        
        return files_content

class SummarizeFilesTool(BaseTool):
    """Tool to summarize individual files using LLM"""
    
    name = "summarize_files"
    description = "Generate summaries for code files"
    
    def __init__(self, openai_api_key: str):
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model="gpt-3.5-turbo",
            temperature=0.3,
            max_tokens=200
        )
    
    def run(self, files_content: Dict[str, str]) -> Dict[str, str]:
        """Generate summaries for each file"""
        summaries = {}
        
        for file_path, content in files_content.items():
            # Truncate very long files
            if len(content) > 10000:
                content = content[:10000] + "\n... (truncated)"
            
            prompt = f"""Provide a concise summary of this code file in 2-3 sentences:
            
File: {file_path}
Content:
{content[:3000]}

Summary:"""
            
            try:
                response = self.llm.predict(prompt)
                summaries[file_path] = response.strip()
            except Exception as e:
                summaries[file_path] = f"Error summarizing: {str(e)}"
        
        return summaries

class CombineSummariesTool(BaseTool):
    """Tool to create overall repository summary"""
    
    name = "combine_summaries"
    description = "Combine file summaries into repository overview"
    
    def __init__(self, openai_api_key: str):
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model="gpt-3.5-turbo",
            temperature=0.3,
            max_tokens=500
        )
    
    def run(self, file_summaries: Dict[str, str], repo_name: str) -> str:
        """Create comprehensive repository summary"""
        summaries_text = "\n".join([
            f"- {path}: {summary}"
            for path, summary in list(file_summaries.items())[:20]  # Limit to prevent token overflow
        ])
        
        prompt = f"""Based on these file summaries, provide a comprehensive overview of the repository "{repo_name}":

{summaries_text}

Provide:
1. Main purpose and functionality
2. Key technologies and frameworks used
3. Project structure overview
4. Notable features

Repository Overview:"""
        
        try:
            response = self.llm.predict(prompt)
            return response.strip()
        except Exception as e:
            return f"Error creating overview: {str(e)}"

# ============================================================================
# AGENT 1: REPO ANALYZER AGENT
# ============================================================================

class RepoAnalyzerAgent:
    """Agent responsible for analyzing GitHub repositories"""
    
    def __init__(self, openai_api_key: str, storage_path: str = "./storage"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(exist_ok=True)
        
        # Initialize tools
        self.clone_tool = CloneRepoTool(str(self.storage_path / "repos"))
        self.parse_tool = ParseFilesTool()
        self.summarize_tool = SummarizeFilesTool(openai_api_key)
        self.combine_tool = CombineSummariesTool(openai_api_key)
        
        # For vector store creation
        self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def analyze_repo(self, github_url: str) -> RepoInfo:
        """Main workflow to analyze a repository"""
        print(f"\n🔍 Starting analysis of {github_url}")
        
        # Step 1: Clone repository
        clone_result = self.clone_tool.run(github_url)
        if not clone_result["success"]:
            raise Exception(f"Failed to clone repo: {clone_result.get('error')}")
        
        repo_path = clone_result["local_path"]
        repo_name = clone_result["repo_name"]
        
        # Step 2: Parse files
        print("📝 Parsing repository files...")
        files_content = self.parse_tool.run(repo_path)
        
        # Step 3: Summarize files
        print("🤖 Generating file summaries...")
        file_summaries = self.summarize_tool.run(files_content)
        
        # Step 4: Create overall summary
        print("📊 Creating repository overview...")
        overall_summary = self.combine_tool.run(file_summaries, repo_name)
        
        # Step 5: Create vector store for RAG
        print("🗄️ Building vector database...")
        vector_store_path = self._create_vector_store(files_content, file_summaries, repo_name)
        
        # Create RepoInfo object
        repo_info = RepoInfo(
            url=github_url,
            name=repo_name,
            local_path=repo_path,
            file_summaries=file_summaries,
            overall_summary=overall_summary,
            vector_store_path=vector_store_path
        )
        
        # Save repo info for later use
        self._save_repo_info(repo_info)
        
        print("✅ Repository analysis complete!")
        return repo_info
    
    def _create_vector_store(self, files_content: Dict[str, str], 
                           summaries: Dict[str, str], repo_name: str) -> str:
        """Create FAISS vector store from repository content"""
        documents = []
        
        # Add file contents as documents
        for file_path, content in files_content.items():
            # Split content into chunks
            chunks = self.text_splitter.split_text(content)
            for chunk in chunks:
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": file_path,
                        "type": "code",
                        "repo": repo_name
                    }
                )
                documents.append(doc)
        
        # Add summaries as documents
        for file_path, summary in summaries.items():
            doc = Document(
                page_content=summary,
                metadata={
                    "source": file_path,
                    "type": "summary",
                    "repo": repo_name
                }
            )
            documents.append(doc)
        
        # Create and save vector store
        vector_store = FAISS.from_documents(documents, self.embeddings)
        vector_store_path = str(self.storage_path / f"vector_store_{repo_name}")
        vector_store.save_local(vector_store_path)
        
        return vector_store_path
    
    def _save_repo_info(self, repo_info: RepoInfo):
        """Save repository information to disk"""
        info_path = self.storage_path / f"repo_info_{repo_info.name}.json"
        with open(info_path, 'w') as f:
            json.dump({
                "url": repo_info.url,
                "name": repo_info.name,
                "local_path": repo_info.local_path,
                "overall_summary": repo_info.overall_summary,
                "vector_store_path": repo_info.vector_store_path,
                "file_summaries": repo_info.file_summaries
            }, f, indent=2)

# ============================================================================
# AGENT 2: CHAT AGENT (RAG)
# ============================================================================

class ChatAgent:
    """Agent for Q&A about repository using RAG"""
    
    def __init__(self, openai_api_key: str):
        self.openai_api_key = openai_api_key
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model="gpt-3.5-turbo",
            temperature=0.5
        )
        self.embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key)
        self.current_qa_chain = None
        self.current_repo = None
    
    def load_repo(self, repo_name: str, vector_store_path: str):
        """Load a repository's vector store for Q&A"""
        print(f"📚 Loading vector store for {repo_name}...")
        
        # Load FAISS vector store
        vector_store = FAISS.load_local(
            vector_store_path, 
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        
        # Create custom prompt
        prompt_template = """You are a helpful assistant analyzing a code repository.
        Use the following context to answer the question about the repository.
        If you don't know the answer, say so - don't make up information.
        
Context from repository:
{context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create RetrievalQA chain
        self.current_qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(
                search_kwargs={"k": 5}  # Retrieve top 5 relevant chunks
            ),
            chain_type_kwargs={"prompt": prompt}
        )
        
        self.current_repo = repo_name
        print(f"✅ Ready to answer questions about {repo_name}")
    
    def ask_question(self, question: str) -> str:
        """Answer a question about the loaded repository"""
        if not self.current_qa_chain:
            return "❌ No repository loaded. Please analyze a repository first."
        
        try:
            response = self.current_qa_chain.run(question)
            return response
        except Exception as e:
            return f"❌ Error answering question: {str(e)}"

# ============================================================================
# AGENT 3: MENTOR AGENT - TOOLS
# ============================================================================

class SuggestFeaturesTool(BaseTool):
    """Tool to suggest features based on repository analysis"""
    
    name = "suggest_features"
    description = "Suggest missing features and improvements"
    
    def __init__(self, openai_api_key: str):
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model="gpt-4" if "gpt-4" in os.environ.get("OPENAI_MODEL", "") else "gpt-3.5-turbo",
            temperature=0.7,
            max_tokens=800
        )
    
    def run(self, repo_summary: str, file_summaries: Dict[str, str]) -> List[Dict[str, str]]:
        """Generate feature suggestions"""
        
        # Create context from summaries
        files_context = "\n".join([
            f"- {path}: {summary[:100]}"
            for path, summary in list(file_summaries.items())[:10]
        ])
        
        prompt = f"""Based on this repository analysis, suggest 5 important features or improvements that could enhance the project:

Repository Overview:
{repo_summary}

Key Files:
{files_context}

Provide suggestions in this format:
1. Feature Name | Description | Priority (High/Medium/Low)

Focus on:
- Missing functionality
- Performance improvements
- Security enhancements
- Better user experience
- Code quality improvements

Suggestions:"""
        
        try:
            response = self.llm.predict(prompt)
            
            # Parse suggestions
            suggestions = []
            for line in response.strip().split('\n'):
                if '|' in line and any(c.isdigit() for c in line[:3]):
                    parts = line.split('|')
                    if len(parts) >= 3:
                        suggestions.append({
                            "feature": parts[0].strip().lstrip('0123456789. '),
                            "description": parts[1].strip(),
                            "priority": parts[2].strip()
                        })
            
            return suggestions
        except Exception as e:
            return [{"feature": "Error", "description": str(e), "priority": "N/A"}]

class YouTubeSearchTool(BaseTool):
    """Tool to search YouTube for tutorials"""
    
    name = "youtube_search"
    description = "Search YouTube for tutorials and resources"
    
    def run(self, query: str, max_results: int = 3) -> List[Dict[str, str]]:
        """Search YouTube and return video links"""
        try:
            results = YoutubeSearch(query, max_results=max_results).to_dict()
            
            formatted_results = []
            for video in results:
                formatted_results.append({
                    "title": video.get("title", ""),
                    "url": f"https://youtube.com{video.get('url_suffix', '')}",
                    "duration": video.get("duration", ""),
                    "channel": video.get("channel", "")
                })
            
            return formatted_results
        except Exception as e:
            print(f"YouTube search error: {e}")
            return []

class GoogleSearchTool(BaseTool):
    """Tool to search Google for documentation and articles"""
    
    name = "google_search"
    description = "Search Google for documentation and tutorials"
    
    def run(self, query: str, num_results: int = 3) -> List[Dict[str, str]]:
        """Search Google and return links"""
        try:
            results = []
            for url in search(query, num_results=num_results):
                results.append({
                    "title": query,  # Google search doesn't return titles
                    "url": url
                })
            
            return results
        except Exception as e:
            print(f"Google search error: {e}")
            return []

# ============================================================================
# AGENT 3: MENTOR AGENT
# ============================================================================

class MentorAgent:
    """Agent for suggesting features and providing learning resources"""
    
    def __init__(self, openai_api_key: str):
        self.suggest_tool = SuggestFeaturesTool(openai_api_key)
        self.youtube_tool = YouTubeSearchTool()
        self.google_tool = GoogleSearchTool()
        
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model="gpt-3.5-turbo",
            temperature=0.5
        )
    
    def suggest_improvements(self, repo_info: RepoInfo) -> List[FeatureSuggestion]:
        """Generate feature suggestions with learning resources"""
        print("\n🎓 Mentor Agent: Analyzing repository for improvements...")
        
        # Step 1: Generate feature suggestions
        print("💡 Generating feature suggestions...")
        suggestions = self.suggest_tool.run(
            repo_info.overall_summary,
            repo_info.file_summaries
        )
        
        # Step 2: Find resources for each suggestion
        feature_suggestions = []
        for suggestion in suggestions[:5]:  # Limit to top 5
            print(f"🔍 Finding resources for: {suggestion['feature']}")
            
            # Search for tutorials and documentation
            search_query = f"{suggestion['feature']} tutorial implementation"
            
            youtube_results = self.youtube_tool.run(search_query, max_results=2)
            google_results = self.google_tool.run(search_query, num_results=2)
            
            # Combine resources
            resources = []
            for yt in youtube_results:
                resources.append({
                    "type": "video",
                    "title": yt["title"],
                    "url": yt["url"],
                    "source": "YouTube"
                })
            
            for g in google_results:
                resources.append({
                    "type": "article",
                    "title": g["title"],
                    "url": g["url"],
                    "source": "Web"
                })
            
            feature_suggestions.append(FeatureSuggestion(
                feature=suggestion["feature"],
                description=suggestion["description"],
                priority=suggestion["priority"],
                resources=resources
            ))
        
        return feature_suggestions

# ============================================================================
# MAIN ORCHESTRATOR
# ============================================================================

class GitHubRepoAnalyzer:
    """Main orchestrator for the multi-agent system"""
    
    def __init__(self, openai_api_key: str):
        self.repo_analyzer = RepoAnalyzerAgent(openai_api_key)
        self.chat_agent = ChatAgent(openai_api_key)
        self.mentor_agent = MentorAgent(openai_api_key)
        self.current_repo_info = None
    
    def analyze_repository(self, github_url: str) -> RepoInfo:
        """Analyze a GitHub repository"""
        self.current_repo_info = self.repo_analyzer.analyze_repo(github_url)
        
        # Load the repo in chat agent
        self.chat_agent.load_repo(
            self.current_repo_info.name,
            self.current_repo_info.vector_store_path
        )
        
        return self.current_repo_info
    
    def ask_about_repo(self, question: str) -> str:
        """Ask a question about the analyzed repository"""
        if not self.current_repo_info:
            return "Please analyze a repository first."
        
        return self.chat_agent.ask_question(question)
    
    def get_feature_suggestions(self) -> List[FeatureSuggestion]:
        """Get feature suggestions and learning resources"""
        if not self.current_repo_info:
            return []
        
        return self.mentor_agent.suggest_improvements(self.current_repo_info)

# ============================================================================
# EXAMPLE USAGE AND WORKFLOW
# ============================================================================

def main():
    """Example workflow demonstrating the multi-agent system"""
    
    # Initialize the system
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "your-api-key-here")
    analyzer = GitHubRepoAnalyzer(OPENAI_API_KEY)
    
    print("=" * 60)
    print("🚀 GitHub Repository Multi-Agent Analyzer")
    print("=" * 60)
    
    # WORKFLOW STEP 1: Analyze Repository
    github_url = "https://github.com/Neeharika2/GiGy"  # Replace with actual URL
    print(f"\n📋 Step 1: Analyzing repository: {github_url}")
    
    try:
        repo_info = analyzer.analyze_repository(github_url)
        print(f"\n✅ Repository analyzed successfully!")
        print(f"📝 Summary: {repo_info.overall_summary[:200]}...")
        
    except Exception as e:
        print(f"❌ Error analyzing repository: {e}")
        return
    
    # WORKFLOW STEP 2: Q&A with Repository
    print("\n" + "=" * 60)
    print("💬 Step 2: Chat with Repository (Q&A)")
    print("=" * 60)
    
    questions = [
        "What is the main purpose of this project?",
        "What technologies and frameworks are used?",
        "Are there any security considerations?",
        "How is the project structured?"
    ]
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        answer = analyzer.ask_about_repo(question)
        print(f"💡 Answer: {answer[:300]}...")
    
    # WORKFLOW STEP 3: Get Feature Suggestions
    print("\n" + "=" * 60)
    print("🎯 Step 3: Feature Suggestions & Learning Resources")
    print("=" * 60)
    
    suggestions = analyzer.get_feature_suggestions()
    
    for i, suggestion in enumerate(suggestions, 1):
        print(f"\n🔸 Feature {i}: {suggestion.feature}")
        print(f"   Priority: {suggestion.priority}")
        print(f"   Description: {suggestion.description}")
        print(f"   Learning Resources:")
        
        for resource in suggestion.resources[:3]:
            print(f"      - [{resource['type']}] {resource['title'][:50]}...")
            print(f"        {resource['url']}")
    
    print("\n" + "=" * 60)
    print("✅ Workflow Complete!")
    print("=" * 60)

# ============================================================================
# INTERACTIVE CLI (Optional)
# ============================================================================

def interactive_mode():
    """Interactive command-line interface for the system"""
    
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
    if not OPENAI_API_KEY:
        print("❌ Please set OPENAI_API_KEY environment variable")
        return
    
    analyzer = GitHubRepoAnalyzer(OPENAI_API_KEY)
    
    print("\n🤖 GitHub Repository Analyzer - Interactive Mode")
    print("Commands: analyze <url>, ask <question>, suggest, quit")
    print("-" * 50)
    
    while True:
        command = input("\n> ").strip().lower()
        
        if command.startswith("analyze "):
            url = command[8:].strip()
            try:
                repo_info = analyzer.analyze_repository(url)
                print(f"✅ Repository analyzed: {repo_info.name}")
            except Exception as e:
                print(f"❌ Error: {e}")
        
        elif command.startswith("ask "):
            question = command[4:].strip()
            answer = analyzer.ask_about_repo(question)
            print(f"💬 {answer}")
        
        elif command == "suggest":
            suggestions = analyzer.get_feature_suggestions()
            for s in suggestions:
                print(f"\n• {s.feature} ({s.priority})")
                print(f"  {s.description}")
        
        elif command == "quit":
            print("👋 Goodbye!")
            break
        
        else:
            print("❓ Unknown command. Try: analyze <url>, ask <question>, suggest, quit")

if __name__ == "__main__":
    # Run example workflow
    # main()
    
    # Or run interactive mode
    interactive_mode()